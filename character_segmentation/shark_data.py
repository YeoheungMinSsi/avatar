"""일반 등급 얼굴의 입만 검수하고 선택한 표본을 별도 폴더로 내보낸다."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from . import DATA

REV = "9bb6f48b27c43f6e8224484bd54a073e308d8cde"
SOURCE = "https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128"
WORK = DATA/"shark_review"
EXCLUDE = ("nsfw", "nude", "naked", "breast", "cleavage", "underwear", "panties", "bra",
           "lingerie", "swimsuit", "bikini", "sexual", "suggestive", "lewd", "ahegao", "ecchi",
           "fetish", "loli", "shota", "bondage", "lick", "tongue_out", "drool", "saliva", "blood",
           "gore", "nippl", "open_shirt", "bathing", "see-through", "upskirt", "thong", "butt")


def eligible(rating, tags):
    words = set((tags or "").lower().split())
    return (rating == "g" and "solo" in words and bool({"sharp_teeth", "shark_teeth"} & words)
            and not any(fragment in word for word in words for fragment in EXCLUDE))


def crop_mouth(row):
    points = np.array(row["landmarks"], dtype=float)
    if points.shape != (28, 3) or not np.isfinite(points).all():
        return None
    mouth = points[24:28]
    width = np.linalg.norm(mouth[2, :2]-mouth[0, :2])
    face = np.linalg.norm(points[0, :2]-points[4, :2])
    if mouth[:, 2].min() < .5 or width < 12 or not .1*face < width < .65*face:
        return None
    x, y = mouth[:, :2].mean(0)
    w, h = .74*width, .55*width
    with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
        if im.size != (128, 128) or min(x-w, y-h, 128-x-w, 128-y-h) < 0:
            return None
        return im.crop((round(x-w), round(y-h), round(x+w), round(y+h))).convert("RGB"), float(width/face)


def collect(shard, folder):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = folder/f"train_{shard:02}.json"
    if path.exists():
        return
    url = f"{SOURCE}/resolve/{REV}/data/train-{shard:05}-of-00030.parquet"
    # 전체 묶음은 메모리에서만 처리한다. 등급·태그 확인 전 이미지 디코딩을 하지 않는다.
    with urllib.request.urlopen(url, timeout=90) as response:
        table = pq.ParquetFile(pa.BufferReader(response.read()))
    records = []
    columns = ["rating", "tag_string_general", "post_id", "md5", "landmarks", "image"]
    for batch in table.iter_batches(batch_size=128, columns=columns):
        for i, (rating, tags) in enumerate(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())):
            if not eligible(rating, tags):
                continue
            row = batch.slice(i, 1).to_pylist()[0]
            result = crop_mouth(row)
            if result is None:
                continue
            crop, ratio = result
            digest = hashlib.sha256(crop.tobytes()).hexdigest()
            crop.save(folder/f"{digest}.png")
            records.append(dict(id=int(row["post_id"]), shard=shard, md5=row["md5"], ratio=ratio,
                                sha256=digest, rating="g"))
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"train {shard} / 후보 {len(records)}", flush=True)


def candidates(folder):
    seen, unique = set(), {}
    for path in sorted(folder.glob("train_*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row["rating"] != "g" or row["md5"] in seen or row["sha256"] in unique:
                continue
            seen.add(row["md5"])
            unique[row["sha256"]] = row
    return list(unique.values())


def review(rows, folder, dest=None):
    if not rows:
        print("검수할 표본이 없습니다.")
        return
    for start in range(0, len(rows), 100):
        page = rows[start:start+100]
        board = Image.new("RGB", (1200, 104*((len(page)+9)//10)), "#121820")
        draw = ImageDraw.Draw(board)
        for i, row in enumerate(page):
            x, y = 120*(i % 10), 104*(i//10)
            with Image.open(folder/(row["sha256"]+".png")) as im:
                board.paste(im.resize((116, 84), Image.Resampling.BICUBIC), (x, y))
            draw.text((x+4, y+84), str(start+i), fill="white", font_size=14)
        board.save((dest or folder)/f"sheet_{start//100}.png")
    print(len(rows), "표본", dest or folder)


def publish(rows, folder, selection, out):
    approved = set(json.loads(selection.read_text(encoding="utf-8")))
    if not approved or not approved.issubset({row["sha256"] for row in rows if row["rating"] == "g"}):
        raise ValueError("검수한 후보의 SHA-256 목록을 확인하세요.")
    chosen = [r for r in rows if r["sha256"] in approved and r["rating"] == "g"]
    if len({row["id"] for row in chosen}) != len(chosen):
        raise ValueError("중복된 원본 ID가 있습니다.")
    verified = []
    for row in chosen:
        with Image.open(folder/(row["sha256"]+".png")) as im:
            if im.mode != "RGB" or hashlib.sha256(im.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError("검수 이후 변경된 이미지입니다.")
            verified.append(im.copy())
    out.mkdir(parents=True, exist_ok=False)
    for row, im in zip(chosen, verified):
        im.save(out/f"{int(row['id'])}.png")
    info = dict(source=SOURCE, revision=REV, split="train", label="sharp_teeth",
                scope="visually reviewed mouth crops, no count labels", samples=chosen)
    (out/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    preview = out/"review"
    preview.mkdir()
    review(chosen, folder, preview)
    print(len(chosen), "검수 완료", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", nargs="+", type=int, choices=range(30))
    p.add_argument("--approved", type=Path, help="검수 완료한 SHA-256 문자열의 JSON 배열")
    p.add_argument("--out", type=Path, default=DATA/"shark_real")
    args = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    for number in args.shards or []:
        collect(number, WORK)
    items = candidates(WORK)
    if args.approved:
        publish(items, WORK, args.approved, args.out)
    else:
        review(items, WORK)
