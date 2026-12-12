import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

if "." in __package__:
    from ..face_detector.model import GRID_SIZE, INPUT_SIZE, create_face_detector
    from ..face_detector.prepare_dataset import letterbox_image
    from ..training_loader import TrainingLoader
else:
    from face_detector.model import GRID_SIZE, INPUT_SIZE, create_face_detector
    from face_detector.prepare_dataset import letterbox_image
    from training_loader import TrainingLoader

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "Data" / "CharacterFace"


@lru_cache(maxsize=5600)
def read_image(path):
    with Image.open(path) as image:
        size = image.size
        image, sx, sy, px, py = letterbox_image(image.convert("RGB"))
    return np.asarray(image), size, (sx, sy, px, py)


def grid_targets(boxes):
    # 각 중심 근처의 격자에 [존재, dx, dy, w, h]를 할당한다.
    g = GRID_SIZE
    target = np.zeros((5, g, g), dtype=np.float32)
    distance = np.full((g, g), np.inf)
    for x, y, w, h in boxes:
        cx, cy = x * g, y * g
        for j in range(max(0, int(cy)-1), min(g, int(cy)+2)):
            for i in range(max(0, int(cx)-1), min(g, int(cx)+2)):
                dx, dy = cx-i, cy-j
                d = (dx-0.5)**2 + (dy-0.5)**2
                if d <= 0.85 and d < distance[j, i]:
                    distance[j, i] = d
                    target[:, j, i] = (1, dx, dy, w, h)
    return torch.from_numpy(target)


def scale_jitter(image, boxes):
    """이미지와 정답을 함께 확대·축소하고 경계에 조금만 남은 얼굴은 제외한다."""
    side = random.randint(160, 384)
    offset = side - INPUT_SIZE
    left, top = [random.randint(min(0, offset), max(0, offset)) for _ in range(2)]
    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    canvas.paste(Image.fromarray(image).resize((side, side), Image.Resampling.BILINEAR), (-left, -top))
    centers = boxes[:, :2] * side - np.array([left, top], dtype=np.float32)
    sizes = boxes[:, 2:] * side
    lo = np.clip(centers - sizes/2, 0, INPUT_SIZE)
    hi = np.clip(centers + sizes/2, 0, INPUT_SIZE)
    keep = ((hi-lo).prod(1) >= 0.5 * sizes.prod(1)) & ((hi-lo).min(1) >= 3)
    if len(boxes) and not keep.any():
        return image, boxes
    transformed = np.concatenate(((lo+hi)/2, hi-lo), axis=1) / INPUT_SIZE
    return np.asarray(canvas), transformed[keep]


class CharacterFaces(Dataset):
    def __init__(self, root=DATA_ROOT, split="train", augment=False, scale_augment=False):
        folder = Path(root) / split
        data = json.loads((folder / "_annotations.coco.json").read_bytes())
        faces = {c["id"] for c in data["categories"] if c["name"] == "face"}
        if not faces:
            raise ValueError("COCO face 라벨이 없습니다.")
        labels = defaultdict(list)
        for ann in data["annotations"]:
            if ann["category_id"] in faces and not ann.get("iscrowd"):
                labels[ann["image_id"]].append(ann["bbox"])
        self.items = [(folder / im["file_name"], labels[im["id"]]) for im in data["images"]]
        self.augment = augment
        self.scale_augment = scale_augment

    def __len__(self):
        return len(self.items)

    def sample(self, index):
        path, labels = self.items[index]
        image, (width, height), (sx, sy, px, py) = read_image(path)
        boxes = []
        for x, y, w, h in labels:
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(width, x+w), min(height, y+h)
            if x2 > x1 and y2 > y1:
                boxes.append(((x1+x2)*sx/2+px, (y1+y2)*sy/2+py, (x2-x1)*sx, (y2-y1)*sy))
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) / INPUT_SIZE
        if self.augment and self.scale_augment and random.random() < 0.65:
            image, boxes = scale_jitter(image, boxes)
        if self.augment and random.random() < 0.5:
            image = image[:, ::-1]
            boxes[:, 0] = 1 - boxes[:, 0]
        return torch.from_numpy(image.copy()).permute(2, 0, 1), boxes

    def __getitem__(self, index):
        image, boxes = self.sample(index)
        return image, grid_targets(boxes)


def build_loader(root, split, batch_size, workers, cuda, scale_augment=False):
    dataset = CharacterFaces(root, split, augment=split == "train", scale_augment=scale_augment)
    return TrainingLoader(dataset, batch_size=batch_size, shuffle=dataset.augment,
                          num_workers=workers, pin_memory=cuda)


def render_preview(path, labels, split, index, total, predictions=None, show_gt=True):
    import cv2

    # 격자 변환 전 원본 COCO 좌표를 사용해 작은 얼굴도 확인할 수 있게 한다.
    with Image.open(path) as source:
        width, height = source.size
        image = source.convert("RGB")
        image.thumbnail((1024, 680))
    w, h = image.size
    canvas = np.full((h + 72, max(w, 560), 3), 28, dtype=np.uint8)
    left = (canvas.shape[1] - w) // 2
    panel = canvas[36:36+h, left:left+w]
    panel[:] = np.asarray(image)[:, :, ::-1]
    for x, y, bw, bh in (labels if show_gt else []):
        p1 = (round(x*w/width), round(y*h/height))
        p2 = (round((x+bw)*w/width)-1, round((y+bh)*h/height)-1)
        cv2.rectangle(panel, p1, p2, (0, 255, 0), 2)
    controls = "A: previous    D / Space: next    Q / Esc: quit"
    status = f"GT boxes: {len(labels)}" if labels else "NO LABELS"
    if predictions is not None:
        red = (55, 55, 255)
        if not show_gt:
            status = "GT hidden"
        cv2.putText(canvas, f"Pred: {len(predictions)}", (canvas.shape[1]-142, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.64, red, 2, cv2.LINE_AA)
        for face in predictions:
            x1, y1, x2, y2 = face["box"]
            x, y = round(x1*w/width), round(y1*h/height)
            cv2.rectangle(panel, (x, y), (round(x2*w/width)-1, round(y2*h/height)-1), red, 2)
            pos = (max(0, min(w-44, x)), y-5 if y >= 19 else y+15)
            for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
                cv2.putText(panel, f"{face['score']:.2f}", pos, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, thickness, cv2.LINE_AA)
        controls = "A: previous    D / Space: next    G: toggle GT    Q: quit"
    color = (0, 255, 0) if labels else (0, 185, 255)
    cv2.putText(canvas, f"{split}   {index+1}/{total}   {status}", (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, controls, (12, h+60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="캐릭터 얼굴 COCO 정답 박스 미리보기")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="train")
    parser.add_argument("--unlabeled", action="store_true", help="라벨 없는 이미지만 표시")
    parser.add_argument("--no-gui", action="store_true", help="통계만 출력")
    args = parser.parse_args()
    dataset = CharacterFaces(args.data_root, args.split)
    unlabeled = [item for item in dataset.items if not item[1]]
    items = unlabeled if args.unlabeled else dataset.items
    print(f"[{args.split}] 전체 {len(dataset)}장 | 얼굴 박스 {sum(len(b) for _, b in dataset.items)}개"
          f" | 라벨 없음 {len(unlabeled)}장", flush=True)
    if args.no_gui or not items:
        return

    browse(items, args.split)


def browse(items, split, predict=None):
    import cv2

    title = "Character Face - Ground Truth" if predict is None else "Character Face - GT vs Prediction"
    print("초록색 박스는 정답입니다. A: 이전 | D 또는 Space: 다음 | Q 또는 Esc: 종료")
    if predict is not None:
        print("빨간색 박스는 모델 예측입니다. G: 정답 표시 전환")
    show_gt = True
    previous = None
    predictions = None
    index = 0
    try:
        while True:
            path, labels = items[index]
            if index != previous:
                print(f"[{index+1}/{len(items)}] {path.name}", flush=True)
                if predict is not None:
                    with Image.open(path) as image:
                        predictions = predict(image.convert("RGB"))
                previous = index
            cv2.imshow(title, render_preview(path, labels, split, index, len(items), predictions, show_gt))
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), ord("Q"), 27, 255):
                break
            if key in (ord("d"), ord("D"), 32):
                index = min(index+1, len(items)-1)
            elif key in (ord("a"), ord("A")):
                index = max(index-1, 0)
            elif predict is not None and key in (ord("g"), ord("G")):
                show_gt = not show_gt
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
