from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, functional as TF

if "." in __package__:  # 프로젝트 루트에서 face.avatar.* 실행
    from ..training_loader import ImageCache, TrainingLoader
else:  # avatar 폴더에서 실행
    from training_loader import ImageCache, TrainingLoader

from .model import INPUT_SIZE, NUM_LANDMARKS
from .topology import correct_training_order

DATA_ROOT = Path(__file__).resolve().parents[1] / "Data" / "LandmarkRGB"
if not DATA_ROOT.exists():
    DATA_ROOT = Path(__file__).resolve().parents[1] / "Data" / "Landmark"
    if not DATA_ROOT.exists():
        DATA_ROOT = Path(__file__).resolve().parents[4] / "Data" / "Landmark"


def parse_wflw_csv(split="train", data_root=DATA_ROOT):
    """WFLW labels.csv에서 (이미지 경로, 98x2 정규화 좌표) 리스트를 읽는다."""
    split_dir = "train_data" if split == "train" else "test_data"
    base_dir = Path(data_root) / split_dir
    csv_path = base_dir / "labels.csv"
    img_dir = base_dir / "imgs"

    if not csv_path.exists():
        raise FileNotFoundError(f"라벨 파일을 찾을 수 없습니다: {csv_path}")

    samples = []
    coord_count = NUM_LANDMARKS * 2
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split(",")
        if len(cols) < coord_count + 1:
            continue

        img_name = Path(cols[-1].strip()).name
        img_path = img_dir / img_name
        if not img_path.exists():
            continue

        coords = [float(v) for v in cols[:coord_count]]
        samples.append((img_path, coords))

    return samples


class WFLWDataset(Dataset):
    def __init__(self, samples, input_size=INPUT_SIZE, training=False):
        # Windows 작업자마다 수백만 개의 Python 좌표 객체를 복제하지 않도록 모아 둔다.
        self.paths = [path for path, _ in samples]
        self.landmarks = torch.tensor(
            [coords for _, coords in samples], dtype=torch.float32
        ).view(len(samples), NUM_LANDMARKS, 2)
        self.input_size = input_size
        self.training = training
        self.corrected = correct_training_order(self.landmarks) if training else 0
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if image.size != (self.input_size, self.input_size):
            image = TF.resize(image, [self.input_size, self.input_size])

        if self.training:
            image = self.color_jitter(image)

        tensor_img = TF.to_tensor(image)  # (3, 112, 112), 0~1 float32
        return tensor_img, self.landmarks[idx]


def build_dataloader(
    split="train",
    batch_size=64,
    input_size=INPUT_SIZE,
    num_workers=0,
    data_root=DATA_ROOT,
    pin_memory=False,
):
    samples = parse_wflw_csv(split=split, data_root=data_root)
    if not samples:
        raise RuntimeError(f"{split} 데이터셋에서 샘플을 찾지 못했습니다.")
    if split == "train":
        check_dynamic_range(samples)

    training = split == "train"
    dataset = WFLWDataset(samples, input_size=input_size, training=training)
    loader = TrainingLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, len(samples)


def check_dynamic_range(samples):
    """일부 배포본은 RGB가 0/1로 양자화되어 있다. 원래 명암은 복구할 수 없다."""
    for path, _ in samples[::max(1, len(samples) // 24)][:24]:
        with Image.open(path) as image:
            if max(high for _, high in image.convert("RGB").getextrema()) > 1:
                return
    raise ValueError("사진이 0/1 값만 포함합니다. python -m face_landmark.prepare_rgb 로 원본을 준비하세요.")


class CachedBatches:
    """고정 크기 WFLW 이미지를 uint8 배치로 읽는다. 색상 증강은 장치에서 수행한다."""
    def __init__(self, loader, workers):
        dataset = loader.dataset
        self.loader = loader
        self.cache = ImageCache(dataset.paths, INPUT_SIZE, workers)
        if len(self.cache.offsets) != len(dataset) or any(
            size != (INPUT_SIZE, INPUT_SIZE) for _, size, _ in self.cache.offsets.values()
        ):
            raise ValueError("--cache는 중복 경로가 없는 112×112 WFLW 데이터만 지원합니다.")
        self.cache.data = self.cache.data.reshape(len(dataset), INPUT_SIZE, INPUT_SIZE, 3)

    def __iter__(self):
        for indices in self.loader.batch_sampler:
            rgb = torch.from_numpy(self.cache.data[indices]).permute(0, 3, 1, 2)
            yield rgb, self.loader.dataset.landmarks[indices]


if __name__ == "__main__":
    import cv2
    import numpy as np

    for split in ("train", "val"):
        try:
            s = parse_wflw_csv(split)
            print(f"[{split}] 샘플 수: {len(s)}장")
        except FileNotFoundError as exc:
            print(f"[{split}] 없음: {exc}")

    loader, _ = build_dataloader("val", batch_size=16)
    images, landmarks = next(iter(loader))
    print(f"배치 형태 -> images: {tuple(images.shape)}, landmarks: {tuple(landmarks.shape)}")
    print("미리보기 조작 -> d: 다음 | a: 이전 | q: 종료")

    # WFLW 98점 부위별 색상 (BGR)
    regions = [
        (0, 33, (255, 160, 60)),    # 턱선 33
        (33, 51, (60, 220, 255)),   # 눈썹 18
        (51, 60, (80, 255, 120)),   # 코 9
        (60, 76, (255, 100, 200)),  # 눈 윤곽 16
        (76, 96, (80, 80, 255)),    # 입 20
        (96, 98, (0, 255, 255)),    # 눈동자 2
    ]

    index = 0
    total = images.shape[0]
    scale = 4
    try:
        while True:
            img = (images[index].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (INPUT_SIZE * scale, INPUT_SIZE * scale), interpolation=cv2.INTER_LINEAR)
            h, w = img.shape[:2]
            pts = landmarks[index].numpy()

            for start, end, color in regions:
                for p in range(start, end):
                    px = int(round(pts[p, 0] * w))
                    py = int(round(pts[p, 1] * h))
                    cv2.circle(img, (px, py), 2 if p < 96 else 4, color, -1)

            cv2.putText(img, f"[{index + 1}/{total}] 98pt WFLW", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("WFLW 98-Point Preview", img)

            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d") and index < total - 1:
                index += 1
            elif key == ord("a") and index > 0:
                index -= 1
    finally:
        cv2.destroyAllWindows()
