"""캐릭터 이미지에서 얼굴을 찾아 원본 픽셀 좌표와 얼굴별 크롭을 저장한다."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from .prepare_dataset import INPUT_SIZE, ROOT, create_face_detector, letterbox_image
from .train import device_for_model, weights_path

DEFAULT_THRESHOLD = 0.625
FAST_THRESHOLD = 0.55
SCALES = (160, INPUT_SIZE, 384, 640)


def load_model(weights=None, device=None):
    path = Path(weights) if weights else weights_path()
    model = create_face_detector()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device or device_for_model()).eval()


def iou(box, others):
    wh = np.maximum(0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]))
    inter = wh.prod(axis=1)
    union = (box[2:]-box[:2]).prod() + (others[:, 2:]-others[:, :2]).prod(axis=1) - inter
    return inter / np.maximum(union, 1e-9)


def decode(grid, threshold=DEFAULT_THRESHOLD, nms=0.4):
    """점수가 높은 순으로 겹치는 후보를 제거한다. 반환값은 정규화 xyxy와 점수."""
    _, h, w = grid.shape
    scores = grid[0].sigmoid().numpy()
    rows, cols = np.where(scores >= threshold)
    dx, dy, bw, bh = grid[1:].numpy()[:, rows, cols]
    x, y = (cols + dx)/w, (rows + dy)/h
    boxes = np.stack([x-bw/2, y-bh/2, x+bw/2, y+bh/2], axis=1).clip(0, 1)
    scores = scores[rows, cols]
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        idx = order[0]
        keep.append(idx)
        remaining = order[1:]
        order = remaining[iou(boxes[idx], boxes[remaining]) <= nms]
    return boxes[keep], scores[keep]


def merge_scales(candidates):
    """크기별 NMS를 통과한 박스를 통합하고 다른 해상도의 지지를 점수에 반영한다."""
    boxes = np.concatenate([b for b, _ in candidates])
    scores = np.concatenate([s for _, s in candidates])
    order = scores.argsort()[::-1]
    merged, confidence = [], []
    while len(order):
        group = iou(boxes[order[0]], boxes[order]) > 0.4
        group[0] = True
        ids = order[group]
        order = order[~group]
        votes = scores[ids]
        merged.append(np.average(boxes[ids], axis=0, weights=votes**3))
        # 두번째 후보가 없으면 그 점수를 0으로 둔다.
        confidence.append(0.7 * votes[0] + 0.15 * votes[:2].sum())
    confidence = np.asarray(confidence)
    order = confidence.argsort()[::-1]
    return np.asarray(merged).reshape(-1, 4)[order], confidence[order]


@torch.inference_mode()
def predict_batch(model, images, threshold, fast=False):
    """각 원본 이미지에 대해 픽셀 좌표 xyxy와 점수 배열을 반환한다."""
    device = next(model.parameters()).device
    candidates = [[] for _ in images]
    for side in ((INPUT_SIZE,) if fast else SCALES):
        padded = [letterbox_image(image, side) for image in images]
        data = np.stack([np.asarray(item[0]) for item in padded])
        x = torch.from_numpy(data).permute(0, 3, 1, 2).to(device).float() / 255
        pred = model(x).float().cpu()
        # 너비·높이 출력은 학습 시 256픽셀 기준이며 중심은 현재 격자 기준이다.
        pred[:, 3:5] *= INPUT_SIZE / side
        for grid, image, (_, sx, sy, px, py), group in zip(pred, images, padded, candidates):
            boxes, scores = decode(grid, threshold if fast else min(threshold, 0.27))
            boxes = (boxes * side - [px, py, px, py]) / [sx, sy, sx, sy]
            boxes = boxes.clip(0, [*image.size, *image.size])
            valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
            group.append((boxes[valid], scores[valid]))
    results = []
    for group in candidates:
        boxes, scores = group[0] if fast else merge_scales(group)
        keep = scores >= threshold
        results.append((boxes[keep], scores[keep]))
    return results


def detect_faces(model, image, threshold=None, fast=False):
    if threshold is None:
        threshold = FAST_THRESHOLD if fast else DEFAULT_THRESHOLD
    boxes, scores = predict_batch(model, [image], threshold, fast)[0]
    boxes = np.rint(boxes).astype(int)
    return [{"box": box.tolist(), "score": float(score)} for box, score in zip(boxes, scores)
            if box[2] > box[0] and box[3] > box[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--fast", action="store_true", help="기존 256픽셀 단일 해상도 추론")
    parser.add_argument("--out", type=Path, help="새 결과 폴더")
    parser.add_argument("--show", action="store_true", help="결과 이미지 열기")
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = FAST_THRESHOLD if args.fast else DEFAULT_THRESHOLD
    if not 0 < args.threshold <= 1:
        parser.error("--threshold는 0보다 크고 1 이하여야 합니다.")
    weights = args.weights or weights_path()
    with Image.open(args.image) as src:
        image = ImageOps.exif_transpose(src).convert("RGBA")
        background = Image.new("RGB", image.size, (114, 114, 114))
        background.paste(image, mask=image.getchannel("A"))
        image = background
    faces = detect_faces(load_model(weights), image, args.threshold, args.fast)
    out = args.out or ROOT / "results" / "character_detector" / args.image.stem
    if not args.out:
        base = out
        version = 1
        while out.exists():
            version += 1
            out = base.with_name(f"{base.name}_{version}")
    out.mkdir(exist_ok=False, parents=True)
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for i, face in enumerate(faces, 1):
        x1, y1, x2, y2 = face["box"]
        face["crop"] = f"face_{i:02d}.png"
        image.crop((x1, y1, x2, y2)).save(out / face["crop"])
        draw.rectangle((x1, y1, x2-1, y2-1), outline="#28ef98", width=max(2, min(image.size)//200))
        draw.text((x1+2, y1+2), f"{i}: {face['score']:.2f}", fill="white", stroke_width=2, stroke_fill="black")
    result.save(out / "detected.png")
    metadata = dict(image=str(args.image), size=image.size, weights=weights.name,
                    threshold=args.threshold, fast=args.fast, faces=faces)
    (out / "faces.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"검출된 얼굴 {len(faces)}개 | {out}")
    if args.show:
        result.show()


if __name__ == "__main__":
    main()
