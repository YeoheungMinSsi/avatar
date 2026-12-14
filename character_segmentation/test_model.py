"""영역별 IoU와 윤곽의 좌표 재구성 오차를 분리해 평가한다."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import CLASSES, weights_path
from .colors import colorize
from .contours import reconstruction_iou
from .model import device_for_model, inputs, load_model, predict_logits
from .prepare_dataset import dataset
from .train import evaluate
from .teeth import analyze
from .extract import clean_teeth


def paired_interval(before, after, repeats=1000, *, classes=None):
    """같은 패치 인덱스를 복원 추출해 두 모델의 전경 mIoU 차이를 구한다."""
    rng = np.random.default_rng(42)
    matrices = np.stack((before, after), axis=1)
    deltas = []
    for _ in range(repeats):
        indices = rng.integers(0, len(matrices), size=len(matrices))
        total = matrices[indices].sum(axis=0)
        tp = total.diagonal(axis1=1, axis2=2)
        union = total.sum(1) + total.sum(2) - tp
        iou = tp / np.maximum(union, 1)
        deltas.append(iou[1] - iou[0])
    values = np.stack(deltas)
    bounds = np.quantile(values[:, 1:].mean(1), [.025, .975]).tolist()
    if classes is None:
        return bounds
    per_class = np.quantile(values, [.025, .975], axis=0).T.tolist()
    return bounds, dict(zip(classes, per_class))


@torch.inference_mode()
def teeth_scores(model, data, device, ensemble):
    """합성 입 패치에 분할·색상 정리·치열 분류를 차례대로 적용한다."""
    from .synthetic import STYLES
    from collections import Counter
    counts = {key: Counter() for key in STYLES}
    for start in range(0, len(data), 48):
        rgb = data[start:start+48, ..., :3].copy()
        logits = predict_logits(model, inputs(rgb, device), ensemble)
        masks = logits.argmax(1).cpu().numpy().astype(np.uint8)
        for j, (img, mask) in enumerate(zip(rgb, masks)):
            clean_teeth(img, mask)
            true = STYLES[(start+j) % len(STYLES)]
            pred = analyze(((0, 0), mask), img)["style"]
            counts[true][pred] += 1
    return counts

@torch.inference_mode()
def browse(model, data, device, ensemble):
    i = 0
    try:
        while True:
            sample = data[i].copy()
            pred = predict_logits(model, inputs(sample[None, ..., :3], device), ensemble).argmax(1)[0].cpu().numpy()
            row = np.hstack((sample[..., :3], colorize(model.task, sample[..., 3]), colorize(model.task, pred)))
            canvas = cv2.resize(row, (960, 320), interpolation=cv2.INTER_NEAREST)
            canvas = cv2.copyMakeBorder(canvas, 42, 0, 0, 0, cv2.BORDER_CONSTANT)
            for x, title in zip((10, 330, 650), (f"{i+1}/{len(data)}   A / D / Q", "Label", "Prediction")):
                cv2.putText(canvas, title, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(model.task, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(0) & 255
            if key in (ord("q"), ord("Q"), 27, 255):
                break
            if key in (ord("d"), ord("D"), 32):
                i = min(i+1, len(data)-1)
            if key in (ord("a"), ord("A")):
                i = max(i-1, 0)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=CLASSES, default="mouth")
    parser.add_argument("--split", choices=("valid", "test"), default="test", help="후보 비교는 valid, 최종 평가는 test")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--compare", type=Path, help="같은 패치에서 비교할 기존 가중치")
    parser.add_argument("--eye-metrics", action="store_true", help="홍채 포함 눈 전체와 1픽셀 경계 IoU 측정")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-ensemble", action="store_true", help="좌우 반전 예측 평균 끄기")
    parser.add_argument("--flip-weight", type=float, help="평가 대상의 좌우 반전 비중만 지정. 비교 기준은 파일 설정 유지")
    parser.add_argument("--teeth", action="store_true", help="입 마스크에서 치열 종류별 분류 결과도 집계")
    args = parser.parse_args()
    if args.flip_weight is not None and (args.no_ensemble or not 0 <= args.flip_weight <= 1):
        parser.error("--flip-weight는 반전 추론 시 0 이상 1 이하로 지정하세요.")
    if args.teeth and args.task != "mouth":
        parser.error("--teeth는 --task mouth에서만 사용할 수 있습니다.")
    if args.eye_metrics and args.task != "face":
        parser.error("--eye-metrics는 --task face에서만 사용할 수 있습니다.")
    data = dataset(args.task, args.split)
    path = args.weights or weights_path(args.task)
    device = device_for_model()
    model = load_model(args.task, path, device)
    if args.flip_weight is not None:
        model.flip_weight = args.flip_weight
    after = [] if args.compare else None
    report = dict(task=args.task, weights=path.name, samples=len(data), split=args.split,
                  architecture=model.architecture, flip_weight=0. if args.no_ensemble else model.flip_weight,
                  labels="synthetic" if args.task == "mouth" else "automatic",
                  ensemble=not args.no_ensemble,
                  **evaluate(model, data, 48, device, ensemble=not args.no_ensemble, per_image=after,
                             eye_metrics=args.eye_metrics))
    if args.compare:
        baseline = load_model(args.task, args.compare, device)
        before = []
        ref = evaluate(baseline, data, 48, device, ensemble=not args.no_ensemble, per_image=before,
                       eye_metrics=args.eye_metrics)
        interval, by_class = paired_interval(np.concatenate(before), np.concatenate(after),
                                             classes=CLASSES[args.task])
        report["comparison"] = dict(weights=args.compare.name, **ref, delta=report["miou"]-ref["miou"],
                                    flip_weight=0. if args.no_ensemble else baseline.flip_weight,
                                    delta_ci95=interval, iou_delta_ci95=by_class)
    if args.task == "mouth":
        from .synthetic import STYLES
        if args.teeth:
            report["teeth"] = teeth_scores(model, data, device, not args.no_ensemble)
            if args.compare:
                report["comparison"]["teeth"] = teeth_scores(baseline, data, device, not args.no_ensemble)
        shark = data[STYLES.index("shark")::len(STYLES)]
        report["shark"] = evaluate(model, shark, 48, device, ensemble=not args.no_ensemble)
        report["upper_shark_mask_reconstruction"] = reconstruction_iou(shark[..., 3] == 4)
        report["outer_mouth_mask_reconstruction"] = reconstruction_iou(data[..., 3] != 0)
    elif args.task == "face":
        report["eye_mask_reconstruction"] = reconstruction_iou(np.isin(data[..., 3], [3, 4]))
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if not args.no_gui:
        browse(model, data, device, not args.no_ensemble)


if __name__ == "__main__":
    main()
