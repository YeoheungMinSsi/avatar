"""캐릭터 얼굴 검출 후 98점 좌표와 덧니 후보를 표시한다. 28·58점 가중치도 지원한다."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

if "." in __package__:
    from ..character_detector import detect_image as detector
else:
    from character_detector import detect_image as detector

from . import COUNT, RESULTS, as58, groups_for, weights_path
from .fangs import mouth_details
from .model import create_model, device_for_model, input_tensor


def nose_enabled(yaw=0.0, pitch=0.0, mode="auto"):
    """렌더링 규칙. 각도는 이미지에서 추정하지 않고 호출자가 제공한다."""
    if not math.isfinite(yaw) or not math.isfinite(pitch):
        raise ValueError("각도는 유한한 도 단위 숫자여야 합니다.")
    return mode == "show" or (mode == "auto" and max(abs(yaw), abs(pitch)) >= 10)


def crop_square(image, box):
    """얼굴 외곽에 여백을 주고 화면 밖 부분도 유지해 역변환을 단순하게 한다."""
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
        raise ValueError(f"얼굴 영역이 이미지 범위를 벗어났습니다: {box}")
    side = round(max(x2-x1, y2-y1) * 1.35)
    left, top = round((x1+x2-side)/2), round((y1+y2-side)/2)
    # 큰 원본에서도 눈과 입의 가는 선이 남도록 축소 시 저역 통과 필터를 적용한다.
    crop = Image.new("RGB", (side, side), (114, 114, 114))
    crop.paste(image, (-left, -top))
    crop = crop.resize((64, 64), Image.Resampling.BILINEAR)
    return crop, (left, top, side)


def project(points, transform, size, show_nose):
    left, top, side = transform
    xy = points * side + [left, top]
    inside = ((xy >= 0) & (xy < size)).all(axis=1)
    raw = xy.round(3).tolist()
    active = inside.copy()
    groups = groups_for(len(points))
    active[slice(*groups["nose"])] &= show_nose
    if len(points) in (58, COUNT):
        p = as58(xy)
        for start, pupil, iris in ((27, 43, "left_iris"), (35, 44, "right_iris")):
            eye = p[start:start+8]
            # 거의 감긴 눈의 기하 중심을 시선 좌표로 사용하지 않는다.
            active[slice(*groups.get(iris, (pupil, pupil+1)))] &= (
                np.linalg.norm(eye[1]-eye[5]) > .16 * np.linalg.norm(eye[3]-eye[7]))
        if len(points) == COUNT:
            active[90:98] &= np.linalg.norm(p[49]-p[55]) > .115*np.linalg.norm(p[46]-p[52])
    return {"points": raw, "active": active.tolist()}


@torch.inference_mode()
def predict_faces(model, image, faces, *, yaw=0, pitch=0, nose="auto"):
    device = next(model.parameters()).device
    show_nose = nose_enabled(yaw, pitch, nose)
    results = []
    for start in range(0, len(faces), 32):
        batch = faces[start:start+32]
        crops, transforms = zip(*(crop_square(image, face["box"]) for face in batch))
        x = input_tensor(np.stack(crops), device)
        points = model(x).cpu().numpy()
        for face, pred, transform in zip(batch, points, transforms, strict=True):
            result = {**face, **project(pred, transform, image.size, show_nose)}
            if len(pred) in (58, COUNT):
                result["fang_candidates"] = []
                mouth = slice(*groups_for(len(pred))["mouth"])
                if all(result["active"][mouth]):
                    old = result["points"][mouth]
                    outline, result["fang_candidates"] = mouth_details(image, old)
                    if outline:
                        result["mouth_before_refinement"] = old
                        result["points"][mouth] = outline
                        if len(pred) == COUNT:
                            # 바깥 입술의 보정량을 같은 방향의 안쪽 입술에도 적용한다.
                            shift = np.asarray(outline) - old
                            pos = np.arange(8)*1.5
                            offset = .5*(shift[np.floor(pos).astype(int)] + shift[np.ceil(pos).astype(int)])
                            inner = np.asarray(result["points"][90:]) + .68*offset + .32*shift.mean(0)
                            result["points"][90:] = inner.round(3).tolist()
                            for i, valid in enumerate(((inner >= 0) & (inner < image.size)).all(1), 90):
                                result["active"][i] &= bool(valid)
            results.append(result)
    return results


def draw_faces(image, faces):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    for face in faces:
        x1, y1, x2, y2 = face["box"]
        groups = groups_for(len(face["points"]))
        radius = max(1, round(max(x2-x1, y2-y1)/100))
        draw.rectangle((x1, y1, x2-1, y2-1), outline="#67d5ff", width=max(1, radius//2))
        for i, ((x, y), active) in enumerate(zip(face["points"], face["active"], strict=True)):
            if active:
                color = "#42ffab"
                if i in range(*groups["nose"]):
                    color = "#ffcb54"
                elif i >= groups["mouth"][0]:
                    color = "#ff7199"
                elif i in range(63, 73) or ("pupils" in groups and i in (43, 44)):
                    color = "#68caff"
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color,
                             outline="#20232e" if radius > 1 else None)
        for candidate in face.get("fang_candidates", []):
            x, y = candidate["tip"]
            r = radius + 1
            draw.polygon([(x-r, y-r), (x+r, y-r), (x, y+r)], fill="#ffcb54", outline="#20232e")
    return result


def open_rgb(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        rgb = Image.new("RGB", image.size, (114, 114, 114))
        rgb.paste(image, mask=image.getchannel("A"))
        return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--weights", type=Path, help="캐릭터 랜드마크 가중치")
    parser.add_argument("--detector-weights", type=Path, help="캐릭터 얼굴 검출 가중치")
    parser.add_argument("--threshold", type=float, help="얼굴 검출 최저 점수")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                           help="검출기 대신 사용할 얼굴 영역(픽셀)")
    selection.add_argument("--all-faces", action="store_true", help="검출된 모든 얼굴 처리")
    parser.add_argument("--yaw", type=float, default=0, help="좌우 각도(도)")
    parser.add_argument("--pitch", type=float, default=0, help="상하 각도(도)")
    parser.add_argument("--nose", choices=("auto", "show", "hide"), default="auto")
    parser.add_argument("--out", type=Path, help="새 결과 폴더")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold는 0 초과 1 이하여야 합니다.")
    if not all(map(math.isfinite, (args.yaw, args.pitch))):
        parser.error("각도는 유한한 값이어야 합니다.")
    image = open_rgb(args.image)
    device = device_for_model()
    weights = args.weights or weights_path()
    det_path = None
    if args.box:
        faces = [{"box": args.box, "score": None}]
    else:
        det_path = args.detector_weights or detector.weights_path()
        det = detector.load_model(det_path, device)
        faces = detector.detect_faces(det, image, args.threshold)
    count = len(faces)
    if not args.all_faces:
        faces = faces[:1]
    model = create_model(weights).to(device).eval()
    try:
        output = predict_faces(model, image, faces, yaw=args.yaw, pitch=args.pitch, nose=args.nose)
    except ValueError as exc:
        parser.error(str(exc))
    folder = args.out or RESULTS / "images" / args.image.stem
    if not args.out:
        n = 1
        while folder.exists():
            n += 1
            folder = folder.with_name(f"{args.image.stem}_{n}")
    folder.mkdir(parents=True, exist_ok=False)
    preview = draw_faces(image, output)
    preview.save(folder / "landmarks.png")
    info = dict(image=str(args.image), size=image.size, coordinates="xy_pixels_exif_corrected",
                weights=weights.name, detector_weights=det_path.name if det_path else None,
                candidates=count, landmark_count=model.num_landmarks,
                groups_end_exclusive=groups_for(model.num_landmarks), yaw=args.yaw, pitch=args.pitch,
                nose_mode=args.nose, faces=output)
    (folder / "landmarks.json").write_text(json.dumps(info, ensure_ascii=False, indent=2,
                                                     allow_nan=False), encoding="utf-8")
    print(f"{weights.name} | 후보 {count}개, 처리 {len(output)}개 | {folder}")
    if not output:
        print("얼굴을 찾지 못했습니다. --box LEFT TOP RIGHT BOTTOM 으로 위치를 지정할 수 있습니다.")
    if not args.no_gui:
        preview.show()


if __name__ == "__main__":
    main()
