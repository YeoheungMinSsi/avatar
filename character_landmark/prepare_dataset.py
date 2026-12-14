"""64×64 얼굴과 원본 28점, 확장한 58점 및 98점 자동 라벨을 연결한다."""
import argparse
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from . import ANCHORS, COUNT, DATA_ROOT, groups_for
from .dense import expand
from .dense98 import expand98


def prepare(root):
    with np.load(root / "landmarks.npz", allow_pickle=False) as data:
        xy = (data["landmarks"].astype(np.float32) + 1) / 2
        keep = data["keep"].astype(bool)
    with zipfile.ZipFile(root / "data.zip") as archive:
        # ZIP에는 data/data/ 아래 동일한 파일이 한 번 더 들어 있다.
        files = sorted(n for n in archive.namelist() if n.startswith("data/")
                       and n.count("/") == 1 and n.endswith(".png"))
        if not files or xy.shape != (len(files), len(ANCHORS), 2) or keep.shape != (len(files),):
            raise ValueError("이미지와 28점 라벨 수가 맞지 않습니다. 다운로드 파일을 확인하세요.")
        keep &= ((xy >= 0) & (xy <= 1)).all(axis=(1, 2))
        keep &= np.linalg.norm(xy[:, 11] - xy[:, 19], axis=1) > 0.1
        seen, rows, dense, dense98 = set(), [], [], []
        tmp = root / "faces.rgb.tmp"
        with tmp.open("wb") as out:
            for idx in np.flatnonzero(keep):
                with Image.open(io.BytesIO(archive.read(files[idx]))) as src:
                    if src.size != (64, 64):
                        raise ValueError(files[idx])
                    rgb = src.convert("RGB").tobytes()
                digest = hashlib.sha256(rgb).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                rows.append(idx)
                image = np.frombuffer(rgb, np.uint8).reshape(64, 64, 3)
                dense.append(expand(image, xy[idx]))
                dense98.append(expand98(image, dense[-1]))
                out.write(rgb)
    if len(rows) < 10:
        raise ValueError("학습·검증·테스트 분할에 필요한 샘플이 부족합니다.")
    order = np.random.default_rng(42).permutation(len(rows))
    train, valid, test = np.split(order, [int(len(rows)*0.8), int(len(rows)*0.9)])
    np.savez(root / "index.tmp.npz", points=xy[rows], points58=np.stack(dense), names=np.array(files)[rows],
             points98=np.stack(dense98), train=train, valid=valid, test=test)
    tmp.replace(root / "faces.rgb")
    (root / "index.tmp.npz").replace(root / "index.npz")
    print(f"원본 {len(files)} | 필터 통과 {keep.sum()} | 중복 제거 후 {len(rows)}")
    print(f"train={len(train)} valid={len(valid)} test={len(test)}")


def upgrade_index(root):
    """기존 RGB와 분할을 그대로 사용하고 인덱스에 98점만 추가한다."""
    path = root / "index.npz"
    with np.load(path, allow_pickle=False) as index:
        data = dict(index)
    rgb = np.memmap(root / "faces.rgb", mode="r", dtype=np.uint8).reshape(-1, 64, 64, 3)
    if "points58" not in data or data["points58"].shape != (len(rgb), 58, 2):
        raise ValueError("58점 캐시가 없습니다. --upgrade 없이 다시 준비하세요.")
    data["points98"] = np.stack([expand98(img, p) for img, p in zip(rgb, data["points58"], strict=True)])
    tmp = root / "index.tmp.npz"
    np.savez(tmp, **data)
    tmp.replace(path)
    print(f"98점 라벨 {len(rgb)}장 | 기존 분할 유지 | {path}")


class Faces:
    """메모리 매핑한 RGB에서 현재 배치만 복사한다."""
    def __init__(self, root, split, count=COUNT):
        groups_for(count)
        if not (root / "index.npz").is_file():
            raise FileNotFoundError("먼저 python -m character_landmark.prepare_dataset 을 실행하세요.")
        with np.load(root / "index.npz", allow_pickle=False) as index:
            self.rows = index[split]
            key = "points" if count == len(ANCHORS) else f"points{count}"
            if key not in index:
                raise ValueError(f"{count}점 라벨을 생성하려면 python -m character_landmark.prepare_dataset 을 실행하세요.")
            self.points = index[key][self.rows]
            self.names = index["names"][self.rows]
        self.rgb = np.memmap(root / "faces.rgb", mode="r", dtype=np.uint8).reshape(-1, 64, 64, 3)

    def __len__(self):
        return len(self.rows)

    def batches(self, batch_size, rng=None):
        order = np.arange(len(self)) if rng is None else rng.permutation(len(self))
        for start in range(0, len(self), batch_size):
            ids = order[start:start+batch_size]
            yield self.rgb[self.rows[ids]], self.points[ids]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--upgrade", action="store_true", help="기존 58점 캐시에 98점만 추가")
    args = parser.parse_args()
    (upgrade_index if args.upgrade else prepare)(args.data_root)
