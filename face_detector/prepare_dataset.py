import math
from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, functional as TF

if "." in __package__:  # 프로젝트 루트에서 face.avatar.* 실행
    from ..training_loader import ImageCache, TrainingLoader
else:  # avatar 폴더에서 실행
    from training_loader import ImageCache, TrainingLoader

from .model import INPUT_SIZE

DATA_ROOT = Path(__file__).resolve().parents[1] / "Data" / "Face"
if not DATA_ROOT.exists():
    DATA_ROOT = Path(__file__).resolve().parents[4] / "Data" / "Face"
PAD_COLOR = (114, 114, 114)


def _find_isolated_safe_crop(target_box, other_boxes, margin=4.0):
    """다른 얼굴 박스와 전혀 겹치지 않으면서 target_box 주변 문맥을 포함하는 안전 크롭 영역을 계산한다."""
    fx1, fy1, fx2, fy2 = target_box
    fw = fx2 - fx1
    fh = fy2 - fy1

    sx1, sy1, sx2, sy2 = 0.0, 0.0, float("inf"), float("inf")
    for ox1, oy1, ox2, oy2 in other_boxes:
        ox1_p = ox1 - margin
        oy1_p = oy1 - margin
        ox2_p = ox2 + margin
        oy2_p = oy2 + margin

        sep_left = fx1 - ox2_p
        sep_right = ox1_p - fx2
        sep_top = fy1 - oy2_p
        sep_bottom = oy1_p - fy2
        best = max(sep_left, sep_right, sep_top, sep_bottom)
        if best <= 0.0:
            return None

        if best == sep_left:
            sx1 = max(sx1, ox2_p)
        elif best == sep_right:
            sx2 = min(sx2, ox1_p)
        elif best == sep_top:
            sy1 = max(sy1, oy2_p)
        else:
            sy2 = min(sy2, oy1_p)

    if fx1 < sx1 or fy1 < sy1 or fx2 > sx2 or fy2 > sy2:
        return None
    if sx2 < float("inf") and (sx2 - sx1) < fw * 2.0:
        return None
    if sy2 < float("inf") and (sy2 - sy1) < fh * 2.0:
        return None

    return (sx1, sy1, sx2, sy2)


def parse_wider_single_face(
    split="train",
    min_box_size=30,
    include_isolated_multi=None,
    data_root=DATA_ROOT,
):
    """
    WIDER FACE 라벨에서 유효한 1인 얼굴 샘플을 추출한다.
    학습(train) 시에는 다인 이미지(2~6명)에서 다른 얼굴과 겹치지 않는 고립 얼굴도 안전 크롭으로 추가한다.
    반환 형식: [(img_path, (has_face, x1, y1, w, h), safe_crop_or_none), ...]
    """
    if include_isolated_multi is None:
        include_isolated_multi = split == "train"

    split_dir = "WIDER_train" if split == "train" else "WIDER_val"
    gt_file = data_root / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"
    img_root = data_root / split_dir / "images"

    if not gt_file.exists():
        raise FileNotFoundError(f"라벨 파일을 찾을 수 없습니다: {gt_file}")

    lines = gt_file.read_text(encoding="utf-8").splitlines()
    samples = []

    i = 0
    total = len(lines)
    while i < total:
        rel_path = lines[i].strip()
        if not rel_path:
            i += 1
            continue

        num_faces = int(lines[i + 1].strip())
        # WIDER FACE는 num_faces == 0일 때도 더미 1줄이 들어있다.
        box_lines = lines[i + 2 : i + 2 + max(num_faces, 1)]
        i += 2 + max(num_faces, 1)

        img_path = img_root / rel_path
        if not img_path.exists():
            continue

        if num_faces == 0:
            samples.append((img_path, (0.0, 0.0, 0.0, 0.0, 0.0), None))
            continue

        if num_faces == 1:
            parts = [int(v) for v in box_lines[0].split()]
            x1, y1, w, h = parts[:4]
            invalid = parts[7]
            if invalid == 1 or w < min_box_size or h < min_box_size:
                continue
            samples.append((img_path, (1.0, float(x1), float(y1), float(w), float(h)), None))
            continue

        if include_isolated_multi and 2 <= num_faces <= 6:
            parsed = []
            for line in box_lines:
                parts = [int(v) for v in line.split()]
                bx1, by1, bw, bh = parts[:4]
                parsed.append((float(bx1), float(by1), float(bx1 + bw), float(by1 + bh), parts[7]))

            min_multi_size = max(min_box_size, 40)
            for idx_k, (fx1, fy1, fx2, fy2, invalid) in enumerate(parsed):
                fw, fh = fx2 - fx1, fy2 - fy1
                if invalid == 1 or fw < min_multi_size or fh < min_multi_size:
                    continue
                others = [b[:4] for idx_j, b in enumerate(parsed) if idx_j != idx_k]
                safe_crop = _find_isolated_safe_crop((fx1, fy1, fx2, fy2), others)
                if safe_crop is not None:
                    samples.append((img_path, (1.0, fx1, fy1, fw, fh), safe_crop))

    return samples


def letterbox_image(image, input_size=INPUT_SIZE, scale_factor=1.0, random_pad=False):
    """종횡비를 유지해 리사이즈한 뒤 input_size 정사각형 캔버스에 패딩한다."""
    img_w, img_h = image.size
    base_scale = input_size / float(max(img_w, img_h))
    scale = base_scale * scale_factor

    new_w = max(1, min(input_size, int(round(img_w * scale))))
    new_h = max(1, min(input_size, int(round(img_h * scale))))
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    slack_x = input_size - new_w
    slack_y = input_size - new_h
    if random_pad:
        pad_x = random.randint(0, slack_x)
        pad_y = random.randint(0, slack_y)
    else:
        pad_x = slack_x // 2
        pad_y = slack_y // 2

    canvas = Image.new("RGB", (input_size, input_size), PAD_COLOR)
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, new_w / float(img_w), new_h / float(img_h), pad_x, pad_y


def _sample_background_crop(image, x1, y1, x2, y2, min_side=64, margin=8.0):
    """단일 얼굴 이미지에서 얼굴과 겹치지 않는 배경 영역을 무작위로 크롭한다."""
    img_w, img_h = image.size
    strips = [
        (0, 0, int(x1 - margin), img_h),
        (int(x2 + margin), 0, img_w, img_h),
        (0, 0, img_w, int(y1 - margin)),
        (0, int(y2 + margin), img_w, img_h),
    ]
    valid = [(sx1, sy1, sx2, sy2) for sx1, sy1, sx2, sy2 in strips if sx2 - sx1 >= min_side and sy2 - sy1 >= min_side]
    if not valid:
        return None

    sx1, sy1, sx2, sy2 = random.choice(valid)
    cw = random.randint(min_side, sx2 - sx1)
    ch = random.randint(min_side, sy2 - sy1)
    cx1 = random.randint(sx1, sx2 - cw)
    cy1 = random.randint(sy1, sy2 - ch)
    return image.crop((cx1, cy1, cx1 + cw, cy1 + ch))


def _rotate_with_box(image, cx, cy, bw, bh, max_angle=15.0):
    """이미지를 ±max_angle 범위로 회전하고 타원 공식으로 얼굴 박스 좌표를 변환한다."""
    angle = random.uniform(-max_angle, max_angle)
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    dx, dy = cx - 0.5, cy - 0.5
    new_cx = 0.5 + dx * cos_a + dy * sin_a
    new_cy = 0.5 - dx * sin_a + dy * cos_a
    new_bw = math.hypot(bw * cos_a, bh * sin_a)
    new_bh = math.hypot(bw * sin_a, bh * cos_a)

    if not (0.02 <= new_cx <= 0.98 and 0.02 <= new_cy <= 0.98):
        return image, cx, cy, bw, bh

    x1 = max(0.0, new_cx - new_bw * 0.5)
    y1 = max(0.0, new_cy - new_bh * 0.5)
    x2 = min(1.0, new_cx + new_bw * 0.5)
    y2 = min(1.0, new_cy + new_bh * 0.5)
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return image, cx, cy, bw, bh

    rotated = image.rotate(angle, resample=Image.BILINEAR, fillcolor=PAD_COLOR)
    return rotated, (x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1


class WiderSingleFaceDataset(Dataset):
    def __init__(self, samples, input_size=INPUT_SIZE, training=False, neg_prob=0.12):
        self.samples = samples
        self.input_size = input_size
        self.training = training
        self.neg_prob = neg_prob
        self.cache = None
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)

    def __len__(self):
        return len(self.samples)

    def cache_images(self, max_side, workers):
        """동일한 WIDER 원본은 한 번만 디코딩하고, 증강은 매 epoch 새로 적용한다."""
        self.cache = ImageCache((row[0] for row in self.samples), max_side, workers)

    def __getitem__(self, idx):
        img_path, (has_face, raw_x1, raw_y1, raw_w, raw_h), safe_crop = self.samples[idx]

        if self.cache:
            image, (orig_w, orig_h) = self.cache[img_path]
        else:
            with Image.open(img_path) as img:
                image, (orig_w, orig_h) = img.convert("RGB"), img.size
        img_w, img_h = image.size
        sx, sy = img_w / orig_w, img_h / orig_h
        raw_x1, raw_w = raw_x1 * sx, raw_w * sx
        raw_y1, raw_h = raw_y1 * sy, raw_h * sy
        if safe_crop is not None:
            safe_crop = tuple(v * s for v, s in zip(safe_crop, (sx, sy, sx, sy)))

        x1 = max(0.0, min(raw_x1, float(img_w)))
        y1 = max(0.0, min(raw_y1, float(img_h)))
        x2 = max(0.0, min(raw_x1 + raw_w, float(img_w)))
        y2 = max(0.0, min(raw_y1 + raw_h, float(img_h)))

        # 다인 이미지에서 추출한 고립 얼굴이면 먼저 다른 얼굴을 배제한 안전 영역으로 크롭
        if safe_crop is not None:
            sx1 = int(max(0.0, min(safe_crop[0], x1)))
            sy1 = int(max(0.0, min(safe_crop[1], y1)))
            sx2 = int(min(float(img_w), max(safe_crop[2], x2)))
            sy2 = int(min(float(img_h), max(safe_crop[3], y2)))
            if sx2 - sx1 >= 32 and sy2 - sy1 >= 32:
                image = image.crop((sx1, sy1, sx2, sy2))
                img_w, img_h = image.size
                x1 -= sx1
                y1 -= sy1
                x2 -= sx1
                y2 -= sy1

        # 학습 시 일정 확률로 얼굴 없는 배경 패치를 합성해 음성(has_face=0) 학습 보강
        if self.training and has_face > 0.5 and safe_crop is None and random.random() < self.neg_prob:
            bg_crop = _sample_background_crop(image, x1, y1, x2, y2)
            if bg_crop is not None:
                image = bg_crop
                img_w, img_h = image.size
                has_face = 0.0
                x1 = y1 = x2 = y2 = 0.0

        if self.training and has_face > 0.5 and random.random() < 0.5:
            # 얼굴을 포함한 영역을 무작위로 잘라내어 크기·위치 다양성 확보
            crop_x1 = int(random.uniform(0.0, x1))
            crop_y1 = int(random.uniform(0.0, y1))
            crop_x2 = int(random.uniform(x2, float(img_w)))
            crop_y2 = int(random.uniform(y2, float(img_h)))
            if crop_x2 - crop_x1 >= 32 and crop_y2 - crop_y1 >= 32:
                image = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                x1 -= crop_x1
                y1 -= crop_y1
                x2 -= crop_x1
                y2 -= crop_y1

        scale_factor = random.uniform(0.6, 1.0) if (self.training and random.random() < 0.3) else 1.0
        image, sx, sy, pad_x, pad_y = letterbox_image(
            image,
            input_size=self.input_size,
            scale_factor=scale_factor,
            random_pad=self.training,
        )

        x1 = x1 * sx + pad_x
        y1 = y1 * sy + pad_y
        x2 = x2 * sx + pad_x
        y2 = y2 * sy + pad_y

        cx = ((x1 + x2) * 0.5) / float(self.input_size)
        cy = ((y1 + y2) * 0.5) / float(self.input_size)
        bw = (x2 - x1) / float(self.input_size)
        bh = (y2 - y1) / float(self.input_size)

        if self.training:
            if has_face > 0.5 and random.random() < 0.5:
                image, cx, cy, bw, bh = _rotate_with_box(image, cx, cy, bw, bh, max_angle=15.0)
            if random.random() < 0.5:
                image = TF.hflip(image)
                if has_face > 0.5:
                    cx = 1.0 - cx
            image = self.color_jitter(image)

        tensor_img = TF.to_tensor(image)  # (3, H, W), 0~1 float32
        target = torch.tensor(
            [has_face, cx * has_face, cy * has_face, bw * has_face, bh * has_face],
            dtype=torch.float32,
        )
        return tensor_img, target


def build_dataloader(
    split="train",
    batch_size=32,
    input_size=INPUT_SIZE,
    min_box_size=30,
    num_workers=0,
    data_root=DATA_ROOT,
    pin_memory=False,
):
    samples = parse_wider_single_face(
        split=split,
        min_box_size=min_box_size,
        data_root=data_root,
    )
    if not samples:
        raise RuntimeError(f"{split} 데이터셋에서 조건에 맞는 샘플을 찾지 못했습니다.")

    training = split == "train"
    dataset = WiderSingleFaceDataset(samples, input_size=input_size, training=training)
    loader = TrainingLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, len(samples)


if __name__ == "__main__":
    import cv2
    import numpy as np

    for split in ("train", "val"):
        samples = parse_wider_single_face(split)
        pos = sum(int(s[1][0]) for s in samples)
        isolated = sum(1 for s in samples if s[2] is not None)
        print(
            f"[{split}] 전체: {len(samples)}장 "
            f"(얼굴 있음: {pos} [다인 고립 크롭: {isolated}] / 없음: {len(samples) - pos})"
        )

    loader, _ = build_dataloader("train", batch_size=16)
    images, targets = next(iter(loader))
    print(f"배치 형태 -> images: {tuple(images.shape)}, targets: {tuple(targets.shape)}")
    print("미리보기 조작 -> d: 다음 | a: 이전 | q: 종료")

    index = 0
    total = images.shape[0]
    try:
        while True:
            img = (images[index].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            has_face, cx, cy, bw, bh = targets[index].tolist()

            if has_face > 0.5:
                h, w = img.shape[:2]
                x1 = int((cx - bw * 0.5) * w)
                y1 = int((cy - bh * 0.5) * h)
                x2 = int((cx + bw * 0.5) * w)
                y2 = int((cy + bh * 0.5) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"[{index + 1}/{total}] has_face={has_face:.0f}"
            cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            cv2.imshow("prepare_dataset check", img)

            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d") and index < total - 1:
                index += 1
            elif key == ord("a") and index > 0:
                index -= 1
    finally:
        cv2.destroyAllWindows()
