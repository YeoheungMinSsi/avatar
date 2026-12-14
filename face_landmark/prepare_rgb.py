"""공식 WFLW 정답과 WIDER FACE 원본으로 112×112 컬러 데이터셋을 재구성한다."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "Data"
URL = ("https://raw.githubusercontent.com/wywu/wywu.github.io/"
       "3a27d793a333df26ee06011df9e26943e61d876f/projects/LAB/support/WFLW_annotations.tar.gz")
SHA256 = "1459ae3bf24f12384da0a4caf16c16312b499abdafbd5cac2d965ebf855c8712"
SIZE = 112


def annotations(data, split):
    archive = data / "WFLW_annotations.tar.gz"
    if not archive.is_file():
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
    else:
        content = archive.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"WFLW 정답 파일의 SHA-256이 다릅니다. {archive}")
    if not archive.exists():
        archive.write_bytes(content)
    name = f"WFLW_annotations/list_98pt_rect_attr_train_test/list_98pt_rect_attr_{split}.txt"
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as f:
        rows = f.extractfile(name).read().decode("utf-8").splitlines()
    if len(rows) != {"train": 7500, "test": 2500}[split]:
        raise ValueError("WFLW 표본 수가 다릅니다.")
    return rows


def prepare(data=DATA, workers=4):
    faces = data / "Face"
    out = data / "LandmarkRGB"
    if not (faces / "WIDER_train" / "images").is_dir():
        raise FileNotFoundError("python scripts/download_data.py --face 로 WIDER FACE를 준비하세요.")
    for split in ("train", "test"):
        rows = annotations(data, split)
        dest = out / f"{split}_data"
        images = dest / "imgs"
        images.mkdir(parents=True, exist_ok=True)

        def convert(item):
            i, row = item
            cols = row.split()
            path = faces / "WIDER_train" / "images" / cols[-1]
            if not path.is_file():
                path = faces / "WIDER_val" / "images" / cols[-1]
            bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                raise ValueError(f"이미지를 열 수 없습니다. {path}")
            p = np.array(cols[:196], dtype=float).reshape(98, 2)
            lo, hi = p.min(0), p.max(0)
            side = float((hi - lo).max() * 1.22)
            origin = (hi + lo - side) / 2
            s = side / SIZE
            x, y = origin + (s - 1) / 2
            crop = cv2.warpAffine(bgr, np.array([[s, 0, x], [0, s, y]]), (SIZE, SIZE),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
            filename = f"{i}_{path.stem}_0.png"
            ok, buf = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError(filename)
            buf.tofile(images / filename)
            values = [f"{v:.9f}" for v in ((p - origin) / side).ravel()]
            return ",".join([*values, *cols[200:206], filename])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            labels = list(pool.map(convert, enumerate(rows)))
        (dest / "labels.csv").write_text("\n".join(labels) + "\n", encoding="utf-8")
        print(f"{dest}  {len(rows):,}장", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    prepare(**vars(parser.parse_args()))
