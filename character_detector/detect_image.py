"""캐릭터 이미지에서 얼굴을 찾아 원본 픽셀 좌표와 얼굴별 크롭을 저장한다."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from .prepare_dataset import INPUT_SIZE, ROOT, TRAIN_SIZE, create_face_detector, letterbox_image
from .pyramid import PyramidDetector, is_pyramid_state
from .train import device_for_model, weights_path

DEFAULT_THRESHOLD = 0.625
FAST_THRESHOLD = 0.55
SCALES = (160, INPUT_SIZE, 384, 640)
PYRAMID_SCALES = (192, TRAIN_SIZE, 896)
RETRY_THRESHOLD = 0.4


def default_threshold(model, fast=False):
    if isinstance(model, PyramidDetector):
        return 0.475 if fast else 0.55
    return FAST_THRESHOLD if fast else DEFAULT_THRESHOLD


def load_model(weights=None, device=None):
    path = Path(weights) if weights else weights_path()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PyramidDetector() if is_pyramid_state(state) else create_face_detector()
    model.load_state_dict(state)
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
def scale_candidates(model, images, side, cutoff):
    """패딩을 제거해 모든 검출 헤드의 후보를 원본 이미지 좌표로 변환한다."""
    device = next(model.parameters()).device
    candidates = [[] for _ in images]
    padded = [letterbox_image(image, side) for image in images]
    data = np.stack([np.asarray(item[0]) for item in padded])
    x = torch.from_numpy(data).permute(0, 3, 1, 2).to(device).float() / 255
    output = model(x)
    if torch.is_tensor(output):
        # v1/v2에서만 256픽셀을 기준으로 박스 크기를 보정한다.
        output[:, 3:5] *= INPUT_SIZE / side
        output = [output]
    for level in output:
        pred = level.float().cpu()
        for grid, image, (_, sx, sy, px, py), group in zip(pred, images, padded, candidates):
            boxes, scores = decode(grid, cutoff)
            boxes = (boxes * side - [px, py, px, py]) / [sx, sy, sx, sy]
            boxes = boxes.clip(0, [*image.size, *image.size])
            valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
            group.append((boxes[valid], scores[valid]))
    return candidates


def collect_candidates(model, images, scales, threshold):
    candidates = [[] for _ in images]
    for side in scales:
        for group, levels in zip(candidates, scale_candidates(model, images, side, min(threshold, 0.27))):
            group.extend(levels)
    results = []
    for group in candidates:
        results.append(group[0] if len(group) == 1 else merge_scales(group))
    return results


def retry_detection(model, image, initial, threshold, floor):
    # 큰 입력은 한 장씩 처리해 재시도 시 최대 메모리 사용량을 제한한다.
    pyramid = isinstance(model, PyramidDetector)
    attempts = [initial]
    for adjusted in (False, True):
        if adjusted:
            source = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1).convert("RGB")
            scales = PYRAMID_SCALES if pyramid else SCALES
        else:
            source = image
            scales = (1152,) if pyramid else (896,)
        boxes, scores = collect_candidates(model, [source], scales, threshold)[0]
        keep = scores >= threshold
        if keep.any():
            return boxes[keep], scores[keep]
        attempts.append((boxes, scores))
    # 기준 완화 시 오탐을 줄이기 위해 가장 높은 점수의 한 건만 채택한다.
    boxes, scores = max(attempts, key=lambda pair: pair[1][0] if len(pair[1]) else 0)
    count = int(len(scores) > 0 and scores[0] >= floor)
    return boxes[:count], scores[:count]


def predict_batch(model, images, threshold=None, fast=False, retry=True):
    """기준을 직접 지정하면 재검출에서도 해당 최저 점수를 지킨다."""
    floor = RETRY_THRESHOLD if threshold is None else threshold
    if threshold is None:
        threshold = default_threshold(model, fast)
    if isinstance(model, PyramidDetector):
        scales = (TRAIN_SIZE,) if fast else PYRAMID_SCALES
    else:
        scales = (INPUT_SIZE,) if fast else SCALES
    results = []
    for image, (boxes, scores) in zip(images, collect_candidates(model, images, scales, threshold)):
        keep = scores >= threshold
        if retry and not fast and not keep.any():
            results.append(retry_detection(model, image, (boxes, scores), threshold, floor))
        else:
            results.append((boxes[keep], scores[keep]))
    return results


def detect_faces(model, image, threshold=None, fast=False, retry=True):
    boxes, scores = predict_batch(model, [image], threshold, fast, retry)[0]
    boxes = np.rint(boxes).astype(int)
    return [{"box": box.tolist(), "score": float(score)} for box, score in zip(boxes, scores)
            if box[2] > box[0] and box[3] > box[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--no-retry", action="store_true", help="얼굴 미검출 시 자동 재시도 끄기")
    parser.add_argument("--fast", action="store_true", help="모델 학습 크기에서 한 번만 추론")
    parser.add_argument("--out", type=Path, help="새 결과 폴더")
    parser.add_argument("--show", action="store_true", help="결과 이미지 열기")
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold는 0보다 크고 1 이하여야 합니다.")
    weights = args.weights or weights_path()
    with Image.open(args.image) as src:
        image = ImageOps.exif_transpose(src).convert("RGBA")
        background = Image.new("RGB", image.size, (114, 114, 114))
        background.paste(image, mask=image.getchannel("A"))
        image = background
    model = load_model(weights)
    retry = not (args.no_retry or args.fast)
    faces = detect_faces(model, image, args.threshold, args.fast, retry)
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
                    threshold=args.threshold or default_threshold(model, args.fast),
                    retry=retry, retry_threshold=(args.threshold or RETRY_THRESHOLD) if retry else None,
                    fast=args.fast, faces=faces)
    (out / "faces.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"검출된 얼굴 {len(faces)}개 | {out}")
    if args.show:
        result.show()


if __name__ == "__main__":
    main()
