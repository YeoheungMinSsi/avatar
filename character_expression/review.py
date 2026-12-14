"""분할 오류와 잘린 획을 검사하고 동일 디자인의 목표 표정을 한 장에 모은다."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import DATA, RESULTS, SIZE


def audit(root):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    seen = set()
    for name in ("train", "valid", "test"):
        path = root/name
        rows = manifest["splits"][name]
        with np.load(path/"pairs.npz", allow_pickle=False) as data:
            ids = data["identity"]
            neutral = data["pose"] == "neutral"
            scale = data["width_ratio"]
            target = data["target"]
            if (len(ids) != rows["pairs"] or len(scale) != 3*len(ids) or not np.all(scale > 0)
                    or not np.isfinite(target).all() or (target[:, 0] > target[:, 1]).any()):
                raise ValueError(f"{name}의 표정 수, 폭 또는 윤곽을 확인하세요.")
        styles = json.loads((path/"styles.json").read_text(encoding="utf-8"))
        group = {s["id"] for s in styles}
        if group & seen or group != set(ids) or ids[neutral].tolist() != [s["id"] for s in styles]:
            raise ValueError(f"{name}의 디자인이 겹치거나 무표정 순서가 다릅니다.")
        seen.update(group)
        m = np.load(path/"ink.npy", mmap_mode="r")
        if m.shape != (len(ids), 3, SIZE, SIZE) or not m.any(axis=(-2, -1)).all():
            raise ValueError(f"{name}의 획 마스크가 비어 있거나 크기가 다릅니다.")
        border = m[..., [0, -1], :].any(axis=(-2, -1)) | m[..., [0, -1]].any(axis=(-2, -1))
        if border.any():
            raise ValueError(f"{name}에서 {int(border.sum())}개 패치의 획이 잘릴 수 있습니다.")
        original = np.load(path/"neutral.npy", mmap_mode="r")
        images = np.load(path/"target.npy", mmap_mode="r")
        if not np.array_equal(original, images[neutral]):
            raise ValueError(f"{name}의 원본과 무표정이 일치하지 않습니다.")
        print(name, len(group), "디자인", len(ids), "표정 쌍", len(ids)*3, "패치 정상")


def sheet(path, dest):
    styles = json.loads((path/"styles.json").read_text(encoding="utf-8"))
    images = np.load(path/"target.npy", mmap_mode="r")
    with np.load(path/"pairs.npz", allow_pickle=False) as data:
        index = {(i, pose): n for n, (i, pose) in enumerate(zip(data["identity"], data["pose"]))}
        widths = data["width_ratio"].reshape(-1, 3)
    names = ("neutral", "half", "wink_l", "smile", "wide", "round", "laugh", "open")
    kinds = ("none", "normal", "single", "double", "shark")
    rows = []
    for kind in kinds:
        candidates = [s for s in styles if s["teeth"] == kind]
        if candidates:
            rows.append(next((s for s in candidates if s["gray"] and not any(r["gray"] for r in rows)),
                             candidates[0]))
    image = np.full((55+116*len(rows), 110+132*len(names), 3), (26, 36, 48), np.uint8)
    def text(x, y, label):
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .53, (216, 238, 230), 1, cv2.LINE_AA)
    for j, name in enumerate(names):
        text(117+j*132, 31, name.replace("_", " ").title())
    for i, style in enumerate(rows):
        y = 44+i*116
        text(12, y+50, style["teeth"].title())
        text(12, y+73, "#"+str(style["id"]))
        for j, pose in enumerate(names):
            row = index[style["id"], pose]
            left, right, mouth = images[row]
            x = 106+j*132
            tile = image[y:y+110, x:x+128]
            tile[:] = left[0, 0]
            tile[:64] = np.hstack([left, right])
            size = max(1, round(SIZE*widths[row, 2]))
            part = cv2.resize(mouth, (size, size), interpolation=cv2.INTER_LINEAR)
            offset = (size-min(46, size))//2
            part = part[offset:offset+46]
            start = 64+(46-len(part))//2
            tile[start:start+len(part), (128-size)//2:(128-size)//2+size] = part
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1].tofile(dest)
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=RESULTS/"pairs.png")
    args = p.parse_args()
    audit(args.data_root)
    sheet(args.data_root/"test", args.out)
