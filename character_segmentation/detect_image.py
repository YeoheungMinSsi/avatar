"""검출 → 98점 또는 58점 → 얼굴·입·머리 분할 → 부위별 원본 RGBA와 가변 길이 윤곽 저장."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

if "." in __package__:
    from ..character_landmark import detect_image as landmarks
else:
    from character_landmark import detect_image as landmarks

from . import RESULTS, weights_path
from .colors import colorize
from .extract import export_region, segment, teeth_template
from .head import head_region
from .model import device_for_model, load_model
from .teeth import ROWS, SAMPLES, analyze, estimate_count, mouth_ratio


def open_source(path):
    """모델에는 회색 바탕의 RGB를 주고 저장용 원본의 투명도는 따로 보존한다."""
    with Image.open(path) as source:
        original = ImageOps.exif_transpose(source).convert("RGBA")
    rgb = Image.new("RGB", original.size, (114, 114, 114))
    rgb.paste(original, mask=original.getchannel("A"))
    return rgb, np.asarray(original)


def preview(rgb, regions):
    board = Image.new("RGB", (960, 350*len(regions)), "#141a25")
    draw = ImageDraw.Draw(board)
    for i, (task, ((x, y), labels)) in enumerate(regions.items()):
        if task == "mouth":
            ys, xs = np.where(labels != 0)
            if len(xs):
                l, t = max(0, xs.min()-8), max(0, ys.min()-8)
                labels = labels[t:ys.max()+9, l:xs.max()+9]
                x, y = x+l, y+t
        h, w = labels.shape
        crop = rgb[y:y+h, x:x+w]
        mask = colorize(task, labels)
        overlay = crop.copy()
        active = labels != 0
        overlay[active] = .42 * crop[active] + .58 * mask[active]
        for j, (title, array) in enumerate((("Original", crop), ("Regions", mask), ("Overlay", overlay))):
            scale = 298 / max(h, w)
            im = Image.fromarray(array).resize((max(1, round(w*scale)), max(1, round(h*scale))),
                                                Image.Resampling.NEAREST if j == 1 else Image.Resampling.BILINEAR)
            board.paste(im, (320*j+(320-im.width)//2, 350*i+33+(310-im.height)//2))
            draw.text((320*j+14, 350*i+10), f"{task.upper()}   {title}", fill="white", font_size=16)
    return board


def save_fallback(folder, regions, style, count, reference=None, *, teeth=None, ref_teeth=None):
    """원본을 보존하고 확인된 상어 치열과 비어 있는 레이어의 표시용 사본을 저장한다."""
    sources = {}
    for name in ROWS:
        seen = name in regions.get("mouth", {}).get("parts", {})
        use_ref = not seen and reference and name in reference["parts"]
        profile = teeth if seen else (ref_teeth if use_ref else None)
        row = (profile or {}).get("rows", {}).get(name, {})
        if style == "auto" and row.get("style") == "shark":
            path = folder / f"auto_{name}.png"
            pixels = np.array(teeth_template("shark", count)[name])
            pixels[pixels[..., 3] > 0, :3] = row["color"]
            Image.fromarray(pixels).save(path)
            sources[name] = dict(source="auto", based_on="original" if seen else "reference",
                                 file=path.name, style="shark", count=count)
        elif seen:
            continue
        elif use_ref:
            sources[name] = {"source": "reference", "file": "../reference/"+reference["parts"][name]["file"]}
            if "span" in row:
                sources[name]["span"] = row["span"]
        elif style not in ("preserve", "auto"):
            path = folder / f"template_{name}.png"
            teeth_template(style, count)[name].save(path)
            sources[name] = {"source": "template", "file": path.name, "style": style, "count": count if style == "shark" else None}
    return sources


def add_character_options(parser):
    parser.add_argument("--no-ensemble", action="store_true", help="좌우 반전 예측 평균 끄기")
    parser.add_argument("--detector-weights", type=Path)
    parser.add_argument("--landmark-weights", type=Path)
    parser.add_argument("--face-weights", type=Path)
    parser.add_argument("--mouth-weights", type=Path)
    head = parser.add_mutually_exclusive_group()
    head.add_argument("--head-weights", type=Path, help="머리 전체 분할 가중치")
    head.add_argument("--face-only", action="store_true", help="기존 얼굴 영역만 사용")
    parser.add_argument("--reference", type=Path, help="같은 캐릭터의 입을 벌린 참고 이미지")
    parser.add_argument("--teeth-style", choices=("auto", "preserve", "normal", "single", "double", "shark"),
                        default="auto", help="자동은 확인된 상어 치열만 재구성. preserve는 원본 유지")
    parser.add_argument("--tooth-count", type=int, help="상어 이빨 한 줄의 개수. 생략하면 입 너비로 계산")
    parser.add_argument("--teeth-samples", type=Path, help="검수한 상어 이빨 표본 JSON")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--threshold", type=float)
    sel = parser.add_mutually_exclusive_group()
    sel.add_argument("--all-faces", action="store_true")
    sel.add_argument("--box", type=int, nargs=4, metavar=("LEFT","TOP","RIGHT","BOTTOM"))
    add_character_options(parser)
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("검출 기준은 0 초과 1 이하여야 합니다.")
    if args.tooth_count is not None and not 3 <= args.tooth_count <= 30:
        parser.error("템플릿의 치아 수는 3~30으로 지정하세요.")
    if args.reference and args.all_faces:
        parser.error("참고 이미지는 한 캐릭터에만 적용합니다. 대상 얼굴을 --box로 고르세요.")
    try:
        extract_image(args)
    except ValueError as exc:
        parser.error(str(exc))


def head_weights(args):
    if args.face_only:
        return None
    if args.head_weights:
        return args.head_weights
    try:
        return weights_path("head")
    except FileNotFoundError:
        print("머리 분할 가중치가 없어 얼굴만 사용합니다. python -m character_segmentation.train --task head")
        return None


def extract_image(args, *, select_box=None):
    device = device_for_model()
    paths = {task: getattr(args, task+"_weights") or weights_path(task) for task in ("face", "mouth")}
    head = head_weights(args)
    if head is not None:
        paths["head"] = head
    models = {task: load_model(task, path, device) for task, path in paths.items()}
    paths["landmark"] = args.landmark_weights or landmarks.weights_path()
    lm = landmarks.create_model(paths["landmark"]).to(device).eval()
    if lm.num_landmarks not in (58, 98):
        raise ValueError("58점 또는 98점 캐릭터 랜드마크 모델이 필요합니다.")
    if not args.box or args.reference:
        paths["detector"] = args.detector_weights or landmarks.detector.weights_path()
        detector = landmarks.detector.load_model(paths["detector"], device)

    def locate(image, box=None, all_faces=False):
        boxes = ([dict(box=box, score=None)] if box else
                 landmarks.detector.detect_faces(detector, image, args.threshold))
        return landmarks.predict_faces(lm, image, boxes if all_faces else boxes[:1])

    image, original = open_source(args.image)
    faces = locate(image, args.box, args.all_faces)
    if not faces and select_box is not None:
        selected = select_box(image)
        if selected is None:
            return None
        faces = locate(image, selected)
    rgb = np.asarray(image)
    folder = args.out or RESULTS / "images" / args.image.stem
    if not args.out:
        i = 1
        while folder.exists():
            i += 1
            folder = folder.with_name(f"{args.image.stem}_{i}")
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(image=str(args.image.resolve()), size=image.size, coordinates="xy_pixels_exif_corrected",
                landmark_count=lm.num_landmarks, groups_end_exclusive=landmarks.groups_for(lm.num_landmarks),
                weights={k: p.name for k,p in paths.items()}, ensemble=not args.no_ensemble, faces=[])
    ref = ref_teeth = None
    if faces and args.reference:
        source, ref_original = open_source(args.reference)
        refs = locate(source)
        if refs:
            ref_rgb = np.asarray(source)
            mouth = segment(ref_rgb, refs[0], models, ensemble=not args.no_ensemble).get("mouth")
            if mouth:
                (folder/"reference").mkdir()
                ref = export_region("mouth", mouth, ref_original, folder/"reference")
                ref_teeth = analyze(mouth, ref_rgb)
        info["reference"] = dict(image=str(args.reference.resolve()), mouth=ref, teeth=ref_teeth)
    for i, face in enumerate(faces, 1):
        dest = folder / f"face_{i:02}"
        dest.mkdir()
        regions = segment(rgb, face, models, ensemble=not args.no_ensemble)
        if "head" in models:
            regions["head"] = head_region(models["head"], rgb, original, face["points"], not args.no_ensemble)
        layers = {k: export_region(k, v, original, dest) for k, v in regions.items()}
        teeth = analyze(regions.get("mouth"), rgb)
        teeth["mode"] = args.teeth_style
        count = args.tooth_count
        if args.teeth_style == "shark" or (args.teeth_style == "auto" and
                any(t and t["style"] == "shark" for t in (teeth, ref_teeth))):
            if count is None:
                teeth["estimate"] = estimate_count(mouth_ratio(face["points"]), args.teeth_samples or SAMPLES)
                count = teeth["estimate"]["count"]
            else:
                teeth["manual_count"] = count
        extra = save_fallback(dest, layers, args.teeth_style, count, ref, teeth=teeth, ref_teeth=ref_teeth)
        info["faces"].append(dict(folder=dest.name, box=face["box"], score=face["score"],
                                  landmarks=face["points"], active=face["active"], regions=layers,
                                  teeth=teeth, fallback=extra))
        if regions:
            panel = preview(rgb, regions)
            panel.save(dest/"preview.png")
            if i == 1 and not args.no_gui:
                panel.show()
    (folder/"layers.json").write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"분할 완료 {len(faces)}개 | {folder}" if faces else "검출된 얼굴이 없습니다. --box로 얼굴을 지정하세요.")
    return folder / "layers.json"


if __name__ == "__main__":
    main()
