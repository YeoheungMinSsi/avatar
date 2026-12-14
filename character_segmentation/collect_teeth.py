"""수집한 COCO 학습 이미지에서 입 마스크와 상대 너비를 추출한다."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATA, ROOT, weights_path
from .extract import clean_teeth, mouth_matrix, predict_region
from .model import device_for_model, load_model
from .teeth import SAMPLES, analyze, mouth_ratio

if "." in __package__:
    from ..character_landmark import as58, detect_image as landmarks
else:
    from character_landmark import as58, detect_image as landmarks


def write_samples(out, reviewed):
    """검수한 이미지의 개수 라벨과 현재 모델로 계산한 상대 너비를 연결한다."""
    index = json.loads((out/"index.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in index["records"]}
    selected = json.loads(reviewed.read_text(encoding="utf-8"))["samples"]
    samples = []
    for item in selected:
        row = rows.get(item["id"])
        if row is None or row["image"].split(".rf.")[0] != item["image"]:
            raise ValueError(f"검수한 이미지가 추출 결과와 일치하지 않습니다. {item['image']}")
        samples.append(dict(item, ratio=round(row["ratio"], 8)))
    result = dict(landmark=index["landmark"], mouth=index["mouth"], split=index["split"], samples=samples)
    with (out/"measurements.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"검수 표본 {len(samples)}개", out/"measurements.json")


def collect(folder, out):
    data = json.loads((folder/"_annotations.coco.json").read_text(encoding="utf-8"))
    device = device_for_model()
    lm_path, mouth_path = landmarks.weights_path(), weights_path("mouth")
    lm = landmarks.create_model(lm_path).to(device).eval()
    model = load_model("mouth", mouth_path, device)
    boxes = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w >= 80 and h >= 60:
            boxes[a["image_id"]].append((a["id"], x, y, x+w, y+h))
    out.mkdir(parents=True, exist_ok=False)
    records = []
    total = 0
    for image in data["images"]:
        region = boxes[image["id"]]
        if not region:
            continue
        with Image.open(folder/image["file_name"]) as src:
            rgb = src.convert("RGB")
        ann = [dict(id=i, box=[max(0, x), max(0, y), min(rgb.width, r), min(rgb.height, b)])
               for i, x, y, r, b in region if x < rgb.width and y < rgb.height and r > 0 and b > 0]
        total += len(ann)
        for face in landmarks.predict_faces(lm, rgb, ann):
            points = as58(np.asarray(face["points"], np.float32))
            lips = points[46:]
            matrix, opened = mouth_matrix(lips)
            if not opened or np.linalg.norm(lips[6]-lips[0]) < 24:
                continue
            result = predict_region(model, np.asarray(rgb), matrix, lips, "mouth_before_refinement" in face)
            if result is None:
                continue
            (x, y), mask = result
            crop = np.asarray(rgb.crop((x, y, x+mask.shape[1], y+mask.shape[0])))
            clean_teeth(crop, mask)
            ratio = mouth_ratio(points)
            if not .06 <= ratio <= .75:
                continue
            row = dict(id=face["id"], image=image["file_name"], ratio=ratio)
            if (mask >= 4).sum() >= 6:
                row["teeth"] = analyze(((0, 0), mask), crop)
                row["file"] = f"{face['id']}.npz"
                np.savez_compressed(out/row["file"], labels=mask, rgb=crop)
            records.append(row)
    info = dict(split=folder.name, landmark=lm_path.name, mouth=mouth_path.name, faces=total, records=records)
    (out/"index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{total} faces, {len(records)} mouths, {sum('file' in r for r in records)} tooth candidates", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT/"Data"/"CharacterFace"/"train")
    p.add_argument("--out", type=Path, default=DATA/"teeth_train")
    p.add_argument("--reviewed", nargs="?", type=Path, const=SAMPLES,
                   help="저장된 index.json에서 검수한 표본의 너비를 다시 읽어 measurements.json 생성")
    args = p.parse_args()
    if args.reviewed is None:
        collect(args.folder, args.out)
    else:
        write_samples(args.out, args.reviewed)
