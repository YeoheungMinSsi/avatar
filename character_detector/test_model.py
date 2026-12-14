"""COCO 얼굴 검출 평가. 각 예측은 겹침 0.5 이상인 정답 하나와만 매칭한다."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch

from .detect_image import default_threshold, detect_faces, iou, load_model, predict_batch
from .prepare_dataset import CharacterFaces, DATA_ROOT, browse, line_art
from .train import device_for_model, weights_path


def matched_labels(boxes, truth):
    used = np.zeros(len(truth), dtype=bool)
    matched = np.full(len(boxes), -1, dtype=int)
    if len(truth):
        for i, box in enumerate(boxes):
            overlap = iou(box, truth)
            overlap[used] = 0
            best = overlap.argmax()
            if overlap[best] >= 0.5:
                used[best] = True
                matched[i] = best
    return matched


def match(boxes, truth):
    return matched_labels(boxes, truth) >= 0


@torch.inference_mode()
def evaluate(model, dataset, batch_size, thresholds=None, fast=False, retry=True, style="original"):
    # 재시도 여부는 각 점수 기준에서 독립적으로 결정한다.
    if retry and not fast and thresholds and len(thresholds) > 1:
        return [evaluate(model, dataset, batch_size, [t], fast, retry, style)[0] for t in thresholds]
    requested = min(thresholds) if thresholds else None
    thresholds = thresholds or [default_threshold(model, fast)]
    start_time = perf_counter()
    total = small_total = multi_total = single_total = multi_faces = 0
    counts = np.zeros((len(thresholds), 8), dtype=int)
    for start in range(0, len(dataset), batch_size):
        items = dataset.items[start:start+batch_size]
        images = []
        for path, _ in items:
            with Image.open(path) as src:
                image = src.convert("RGB")
                if style == "gray":
                    image = ImageOps.grayscale(image).convert("RGB")
                elif style == "sketch":
                    image = line_art(image)
                images.append(image)
        results = predict_batch(model, images, requested, fast, retry)
        for (boxes, scores), (_, labels), image in zip(results, items, images):
            total += len(labels)
            multi_total += len(labels) > 1
            single_total += len(labels) == 1
            multi_faces += len(labels) if len(labels) > 1 else 0
            truth = np.array(labels, dtype=float).reshape(-1, 4)
            small = np.sqrt(truth[:, 2:].prod(axis=1)) * 256 / max(image.size) <= 16
            small_total += small.sum()
            truth[:, 2:] += truth[:, :2]
            matches = matched_labels(boxes, truth)
            for row, threshold in zip(counts, thresholds):
                selected = scores >= threshold if requested is not None else np.ones(len(scores), dtype=bool)
                hits = matches[selected & (matches >= 0)]
                all_found = len(labels) > 1 and len(hits) == len(labels)
                single_ok = len(labels) == 1 and len(matches) and selected[0] and matches[0] >= 0
                row += (len(hits), selected.sum(), small[hits].sum(), all_found,
                        all_found and selected.sum() == len(labels), single_ok,
                        len(hits) if len(labels) > 1 else 0, bool(labels) and not len(hits))
    elapsed = perf_counter() - start_time
    print(f"images={len(dataset)} faces={total} IoU>=0.50")
    rows = []
    for threshold, values in zip(thresholds, counts):
        tp, n, small_hits, found, exact, single, multi_hits, missed = map(int, values)
        rows.append(dict(threshold=threshold, images=len(dataset), tp=tp, fp=n-tp, fn=total-tp,
                         precision=tp/max(n, 1), recall=tp/max(total, 1), f1=2*tp/max(n+total, 1),
                         small_hits=small_hits, small_total=int(small_total),
                         multi_found=found, multi_exact=exact, multi_total=multi_total,
                         multi_hits=multi_hits, multi_faces=multi_faces, single_top1=single,
                         single_total=single_total, missed_images=missed, seconds=round(elapsed, 2)))
        print(f"score={threshold:.3f} TP={tp} FP={n-tp} FN={total-tp} "
              f"precision={tp/max(n,1):.4f} recall={tp/max(total,1):.4f} F1={2*tp/max(n+total,1):.4f} "
              f"small={small_hits}/{small_total} multi={found}/{multi_total} "
              f"multi_exact={exact}/{multi_total} single={single}/{single_total} missed_images={missed}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--threshold", type=float, nargs="+")
    parser.add_argument("--no-retry", action="store_true", help="자동 재검출 끄기")
    parser.add_argument("--style", choices=["original", "gray", "sketch"], default="original",
                        help="수치 평가용 이미지 변환 (--no-gui)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fast", action="store_true", help="모델 학습 크기에서 한 번만 추론")
    parser.add_argument("--report", type=Path, help="평가 지표를 JSON으로 저장 (--no-gui)")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--no-gui", action="store_true", help="비교 창 없이 전체 수치 평가만 실행")
    display.add_argument("--show", dest="no_gui", action="store_false", help=argparse.SUPPRESS)
    parser.set_defaults(no_gui=False)
    args = parser.parse_args()
    if args.report and not args.no_gui:
        parser.error("--report에는 --no-gui가 필요합니다.")
    if args.style != "original" and not args.no_gui:
        parser.error("--style에는 --no-gui가 필요합니다.")
    if args.batch_size < 1 or not all(0 < t <= 1 for t in args.threshold or []):
        parser.error("배치 크기는 양수, 검출 기준은 0 초과 1 이하여야 합니다.")
    if not args.no_gui and args.threshold and len(args.threshold) != 1:
        parser.error("여러 검출 기준을 비교하려면 --no-gui를 추가하세요.")
    path = args.weights or weights_path()
    device = device_for_model()
    print(device, path, args.split)
    model = load_model(path, device)
    retry = not (args.no_retry or args.fast)
    dataset = CharacterFaces(args.data_root, args.split)
    if not args.no_gui:
        if not dataset.items:
            parser.error("표시할 이미지가 없습니다.")
        threshold = args.threshold[0] if args.threshold else None
        browse(dataset.items, args.split, lambda image: detect_faces(model, image, threshold, args.fast, retry))
    else:
        rows = evaluate(model, dataset, args.batch_size, args.threshold, args.fast, retry, args.style)
        if args.report:
            report = dict(weights=path.name, split=args.split, fast=args.fast, retry=retry,
                          auto_threshold=args.threshold is None, style=args.style, metrics=rows)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as file:
                json.dump(report, file, indent=2)


if __name__ == "__main__":
    main()
