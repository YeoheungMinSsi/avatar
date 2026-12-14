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


@torch.inference_mode()
def teeth_scores(model, data, device, ensemble):
    """합성 입 테스트 패치에 분할·색상 정리·치열 분류를 차례대로 적용한다."""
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
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-ensemble", action="store_true", help="좌우 반전 예측 평균 끄기")
    parser.add_argument("--teeth", action="store_true", help="입 마스크에서 치열 종류별 분류 결과도 집계")
    args = parser.parse_args()
    if args.teeth and args.task != "mouth":
        parser.error("--teeth는 --task mouth에서만 사용할 수 있습니다.")
    data = dataset(args.task, "test")
    path = args.weights or weights_path(args.task)
    device = device_for_model()
    model = load_model(args.task, path, device)
    report = dict(task=args.task, weights=path.name, samples=len(data),
                  labels="synthetic" if args.task == "mouth" else "automatic",
                  ensemble=not args.no_ensemble,
                  **evaluate(model, data, 48, device, ensemble=not args.no_ensemble))
    if args.task == "mouth":
        from .synthetic import STYLES
        if args.teeth:
            report["teeth"] = teeth_scores(model, data, device, not args.no_ensemble)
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
