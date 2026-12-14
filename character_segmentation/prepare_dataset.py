"""얼굴을 128px로 정렬하고 부위별 학습 마스크를 준비한다."""
import argparse
import io

import cv2
import numpy as np
from PIL import Image

from . import DATA

SIZE = 128
SPLITS = ("train", "valid", "test")


def face_square(points):
    """28점의 턱 양끝과 턱끝에 맞춰 추론과 학습에 같은 영역을 사용한다."""
    left, right, chin = points[[0, 4, 2]]
    mid = (left + right) / 2
    center = mid + .16 * (chin - mid)
    side = max(np.linalg.norm(right - left), 1.75 * np.linalg.norm(chin-mid), 2) * 1.42
    return (*np.rint(center-side/2).astype(int).tolist(), round(float(side)))


def head_square(points):
    """턱 좌우와 끝점을 이용해 머리카락과 귀까지 포함할 범위를 잡는다."""
    left, right, chin = points[[0, 4, 2]]
    mid = (left+right)*.5
    width = max(np.linalg.norm(right-left), 1.65*np.linalg.norm(chin-mid), 2)
    side = round(float(width)*2.20)
    center = mid - .08*(chin-mid)
    return (*np.rint(center-side/2).astype(int).tolist(), side)


def head_labels(parts):
    labels = np.zeros_like(parts)
    labels[(parts == 2) | ((parts >= 4) & (parts <= 9))] = 1
    labels[parts == 3] = 2
    labels[parts == 1] = 3
    return labels


def aligned(image, square, mask=False):
    x, y, s = square
    matrix = np.array([[SIZE/s, 0, -x*SIZE/s], [0, SIZE/s, -y*SIZE/s]])
    return cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR,
                          borderValue=0 if mask else (114, 114, 114))


def face_labels(rgb, parts):
    # 목·의상·머리카락 제외. 코는 피부에 포함하고 눈동자 영역은 눈 안에서 근사한다.
    labels = np.zeros_like(parts)
    labels[(parts == 2) | (parts == 8)] = 1
    labels[(parts == 6) | (parts == 7)] = 2
    labels[parts == 9] = 5
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for eye_id in (4, 5):
        eye = parts == eye_id
        labels[eye] = 3
        y, x = np.where(eye)
        if len(x) < 10:
            continue
        w, h = np.ptp(x)+1, np.ptp(y)+1
        if h < .23 * w:
            continue
        # 위 속눈썹의 영향을 줄여 어두운 홍채 영역의 가중 중심을 구한다.
        dark = np.maximum(190 - gray[y, x].astype(np.float32), 0)
        weight = (dark + 5) * np.exp(-((y-y.mean())/(.38*h))**2 - ((x-x.mean())/(.42*w))**2)
        cx, cy = np.average(x, weights=weight), np.average(y, weights=weight)
        iris = ((x-cx)/min(.34*w, .49*h))**2 + ((y-cy)/(.45*h))**2 <= 1
        labels[y[iris], x[iris]] = 4
    return labels


def prepare_faces(task="face"):
    import pyarrow.parquet as pq
    seen = set()
    for split in SPLITS:
        tmp = DATA / f"{task}_{split}.tmp"
        count = 0
        with tmp.open("wb") as out:
            for path in sorted(DATA.glob(split + "*.parquet")):
                for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        if row["rating"] != "g" or row["md5"] in seen:
                            continue
                        points = np.asarray(row["landmarks"], np.float32)
                        if not np.isfinite(points).all() or points[:, 2].mean() < .5:
                            continue
                        square = face_square(points[:, :2])
                        if square[2] < 38:
                            continue
                        if task == "head":
                            square = head_square(points[:, :2])
                        rgb = aligned(np.array(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")), square)
                        parts = aligned(np.array(Image.open(io.BytesIO(row["parse"]["bytes"]))), square, True)
                        labels = head_labels(parts) if task == "head" else face_labels(rgb, parts)
                        if (labels == 1).sum() < (160 if task == "head" else 400):
                            continue
                        seen.add(row["md5"])
                        out.write(np.dstack((rgb, labels)).tobytes())
                        count += 1
        if not count:
            raise ValueError("python -m character_segmentation.download 를 먼저 실행하세요.")
        tmp.replace(DATA / f"{task}_{split}.bin")
        print(f"{task} {split}: {count}", flush=True)


def dataset(task, split):
    path = DATA / f"{task}_{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"python -m character_segmentation.prepare_dataset --task {task} 를 실행하세요.")
    return np.memmap(path, mode="r", dtype=np.uint8).reshape(-1, SIZE, SIZE, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("face", "mouth", "head", "both"), default="both")
    task = parser.parse_args().task
    DATA.mkdir(exist_ok=True, parents=True)
    if task == "head":
        prepare_faces("head")
    if task in ("face", "both"):
        prepare_faces()
    if task in ("mouth", "both"):
        from .synthetic import prepare_mouths
        prepare_mouths()
