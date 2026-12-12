"""COCO 얼굴 검출 평가. 각 예측은 겹침 0.5 이상인 정답 하나와만 매칭한다."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .detect_image import DEFAULT_THRESHOLD, FAST_THRESHOLD, detect_faces, iou, load_model, predict_batch
from .prepare_dataset import CharacterFaces, DATA_ROOT, browse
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
def evaluate(model, dataset, batch_size, thresholds, fast=False):
    total = 0
    counts = np.zeros((len(thresholds), 3), dtype=int)
    small_total = 0
    for start in range(0, len(dataset), batch_size):
        items = dataset.items[start:start+batch_size]
        images = []
        for path, _ in items:
            with Image.open(path) as src:
                images.append(src.convert("RGB"))
        results = predict_batch(model, images, min(thresholds), fast)
        for (boxes, scores), (_, labels), image in zip(results, items, images):
            total += len(labels)
            truth = np.array(labels, dtype=float).reshape(-1, 4)
            small = np.sqrt(truth[:, 2:].prod(axis=1)) * 256 / max(image.size) <= 16
            small_total += small.sum()
            truth[:, 2:] += truth[:, :2]
            matches = matched_labels(boxes, truth)
            for row, threshold in zip(counts, thresholds):
                selected = scores >= threshold
                hits = matches[selected & (matches >= 0)]
                row += (len(hits), selected.sum(), small[hits].sum())
    print(f"images={len(dataset)} faces={total} IoU>=0.50")
    for threshold, (tp, n, small_hits) in zip(thresholds, counts):
        print(f"score={threshold:.3f} TP={tp} FP={n-tp} FN={total-tp} "
              f"precision={tp/max(n,1):.4f} recall={tp/max(total,1):.4f} F1={2*tp/max(n+total,1):.4f} "
              f"small={small_hits}/{small_total}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--threshold", type=float, nargs="+")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fast", action="store_true", help="기존 256픽셀 단일 해상도 추론")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--no-gui", action="store_true", help="비교 창 없이 전체 수치 평가만 실행")
    display.add_argument("--show", dest="no_gui", action="store_false", help=argparse.SUPPRESS)
    parser.set_defaults(no_gui=False)
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = [FAST_THRESHOLD if args.fast else DEFAULT_THRESHOLD]
    if args.batch_size < 1 or not all(0 < t <= 1 for t in args.threshold):
        parser.error("배치 크기는 양수, 검출 기준은 0 초과 1 이하여야 합니다.")
    if not args.no_gui and len(args.threshold) != 1:
        parser.error("여러 검출 기준을 비교하려면 --no-gui를 추가하세요.")
    path = args.weights or weights_path()
    device = device_for_model()
    print(device, path, args.split)
    model = load_model(path, device)
    dataset = CharacterFaces(args.data_root, args.split)
    if not args.no_gui:
        if not dataset.items:
            parser.error("표시할 이미지가 없습니다.")
        browse(dataset.items, args.split, lambda image: detect_faces(model, image, args.threshold[0], args.fast))
    else:
        evaluate(model, dataset, args.batch_size, args.threshold, args.fast)


if __name__ == "__main__":
    main()
