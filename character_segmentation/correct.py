"""분할 라벨을 원본 위에서 수정하고 새 폴더에 마스크·RGBA·윤곽을 함께 저장한다."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import CLASSES
from .colors import colorize
from .detect_image import open_source, preview
from .extract import export_region
from .teeth import analyze


@dataclass
class Layers:
    path: Path
    info: dict
    face: dict
    rgb: np.ndarray
    original: np.ndarray
    regions: dict
    extras: dict


def read_layers(path, index=1, source=None):
    path = Path(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    if not 1 <= index <= len(info["faces"]):
        raise ValueError("지정한 얼굴이 없습니다. --image와 --box로 영역을 직접 지정하세요.")
    face = info["faces"][index-1]
    if np.shape(face["landmarks"]) not in ((58, 2), (98, 2)) or not np.isfinite(face["landmarks"]).all():
        raise ValueError("유효한 캐릭터 58점 또는 98점 좌표가 필요합니다.")
    image_path = Path(source or info["image"])
    image, original = open_source(image_path)
    if list(image.size) != info["size"]:
        raise ValueError("원본 이미지와 분할 결과의 크기가 다릅니다.")
    info["image"] = str(image_path.resolve())
    folder = path.parent / face["folder"]
    regions = {}
    for task, spec in face["regions"].items():
        x, y = spec["origin"]
        w, h = spec["size"]
        with Image.open(folder / f"{task}_labels.png") as raw:
            mask = np.array(raw)
        if (tuple(spec["classes"]) != CLASSES[task] or mask.shape != (h, w)
                or mask.max() >= len(CLASSES[task]) or min(x, y) < 0
                or x+w > image.width or y+h > image.height):
            raise ValueError(f"{task} 라벨의 종류 또는 영역이 원본과 일치하지 않습니다.")
        regions[task] = ([x, y], mask)
    if "face" not in regions:
        raise ValueError("얼굴 분할 영역이 없습니다. 이미지의 얼굴 범위를 확인하세요.")
    extras = {}
    for name, entry in face.get("fallback", {}).items():
        if name in ("upper_teeth", "lower_teeth"):
            with Image.open(folder / entry["file"]) as raw:
                extras[name] = np.array(raw.convert("RGBA"))
    return Layers(path, info, face, np.asarray(image), original, regions, extras)


def save_copy(data, out):
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "face_01"
    dest.mkdir()
    regions = {task: export_region(task, region, data.original, dest) for task, region in data.regions.items()}
    extra = {}
    for name, pixels in data.extras.items():
        if data.face["fallback"][name].get("based_on") == "original":
            continue
        if name in regions.get("mouth", {}).get("parts", {}):
            continue
        file = f"fallback_{name}.png"
        Image.fromarray(pixels).save(dest / file)
        extra[name] = dict(data.face["fallback"][name], file=file)
    # 사용자가 수정한 원본 치열은 이전 자동 템플릿보다 우선한다.
    teeth = analyze(data.regions.get("mouth"), data.rgb)
    teeth["mode"] = "preserve"
    face = dict(data.face, folder=dest.name, regions=regions, fallback=extra, teeth=teeth)
    info = dict(data.info, faces=[face], corrected_from=str(data.path.resolve()))
    info.pop("reference", None)
    preview(data.rgb, data.regions).save(dest / "preview.png")
    result = out / "layers.json"
    result.write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return result


def edit(data, out):
    title = "Character masks"
    if "mouth" not in data.regions:
        # 입 점이 프레임 밖으로 벗어나 자동 마스크가 빠진 경우에도 그릴 수 있다.
        (x, y), face_mask = data.regions["face"]
        data.regions["mouth"] = ([x, y], np.zeros_like(face_mask))
    tasks = list(data.regions)
    task = tasks[0]
    selected, radius, last, undo, opacity = 1, 5, None, [], .52

    def draw(event, x, y, flags, param):
        nonlocal last
        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            last = None
            return
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            undo.append((task, mask.copy()))
            del undo[:-12]
            last = None
        elif event != cv2.EVENT_MOUSEMOVE or not flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
            return
        if not (0 <= x < view_w and 0 <= y < view_h):
            last = None
            return
        pt = (int(x*w/view_w), int(y*h/view_h))
        value = 0 if flags & cv2.EVENT_FLAG_RBUTTON or event == cv2.EVENT_RBUTTONDOWN else selected
        cv2.line(mask, last or pt, pt, value, max(1, round(2*radius/scale)))
        last = pt

    cv2.namedWindow(title)
    attached = False
    try:
        while True:
            if selected >= len(CLASSES[task]):
                selected = 1
            (x, y), mask = data.regions[task]
            h, w = mask.shape
            scale = min(800/w, 620/h)
            view_w, view_h = max(1, round(w*scale)), max(1, round(h*scale))
            crop = data.rgb[y:y+h, x:x+w]
            if not attached:
                cv2.setMouseCallback(title, draw)
                attached = True
            tinted = cv2.addWeighted(crop, 1-opacity, colorize(task, mask), opacity, 0)
            panel = np.zeros((view_h+90, 820, 3), np.uint8)
            panel[:view_h, :view_w] = cv2.resize(tinted, (view_w, view_h), interpolation=cv2.INTER_NEAREST)
            lines = [f"{task}    Brush {radius}    Selected {selected} {CLASSES[task][selected]}",
                     "    ".join(f"{k} {name}" for k, name in enumerate(CLASSES[task])),
                     "Tab region   [ ] size   Right erase   Z undo   V original   S save   Q cancel"]
            for i, line in enumerate(lines):
                cv2.putText(panel, line, (8, view_h+22+27*i), cv2.FONT_HERSHEY_SIMPLEX,
                            .54, (240, 244, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(25) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) == 0:
                return
            if key == ord("s"):
                print("수정본 저장", save_copy(data, out))
                return
            if key == 9:
                task = tasks[(tasks.index(task)+1) % len(tasks)]
                last = None
            elif ord("0") <= key < ord("0")+len(CLASSES[task]):
                selected = key-ord("0")
            elif key in (ord("["), ord("]")):
                radius = min(45, max(1, radius + (1 if key == ord("]") else -1)))
            elif key == ord("z") and undo:
                task, previous = undo.pop()
                data.regions[task][1][:] = previous
                last = None
            elif key == ord("v"):
                opacity = 0 if opacity else .52
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", required=True, type=Path)
    parser.add_argument("--face", type=int, default=1)
    parser.add_argument("--source-image", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = read_layers(args.layers, args.face, args.source_image)
    folder = args.layers.resolve().parent
    out = args.out or folder.with_name(folder.name + "_corrected")
    if out.exists():
        parser.error("수정본 저장에 사용할 새 폴더를 --out으로 지정하세요.")
    edit(data, out)
