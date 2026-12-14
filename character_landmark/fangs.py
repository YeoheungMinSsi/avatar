"""원본 이미지의 입 윤곽 보정과 덧니 후보 검출."""
import cv2
import numpy as np
from PIL import Image


def mouth_patch(image, mouth):
    left, top, right, bottom = np.asarray(mouth, np.float32)[::3]
    width = np.linalg.norm(right - left)
    if width < 32:
        return None
    axis = (right - left) / width
    down = np.array([-axis[1], axis[0]])
    height = (bottom - top) @ down
    if height < width * .115:
        return None
    # 입꼬리를 잇는 축의 길이를 128픽셀로 맞춰 고개 기울기의 영향을 줄인다.
    scale = width / 128
    origin = left - (32 * axis + 80 * down) * scale
    inverse = np.column_stack((axis * scale, down * scale, origin))
    patch = image.transform((192, 160), Image.Transform.AFFINE, tuple(inverse.ravel()),
                            resample=Image.Resampling.BILINEAR)
    return np.asarray(patch), inverse, height / scale


def refine_outline(rgb, inverse, height):
    """입 중심을 둘러싼 선명한 윤곽이 하나일 때만 위아래 경계를 다시 샘플링한다."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 입 주변 피부와 색이 유사한 영역은 배제한다.
    skin = float(np.median(gray[25:45, 48:144]))
    dark = (gray < min(205, skin-35)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (96, 80), False) <= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (101 <= w <= 163 and .65*height <= h <= 2.05*height
                and 0 < y < y+h < 160 and 0 < x < x+w < 192
                and abs(x+w/2-96) < 15 and abs(y+h/2-80) < .45*height
                and cv2.contourArea(contour) >= .48*w*h):
            continue
        boundary = contour[:, 0, :]
        upper, lower = [], []
        for t in (0, .1, .3, .5, .7, .9, 1):
            col = x + round(t*(w-1))
            ys = boundary[boundary[:, 0] == col, 1]
            if t in (0, 1):
                upper.append((col, ys.mean()))
            else:
                upper.append((col, ys.min()))
                lower.append((col, ys.max()))
        points = np.array(upper + lower[::-1])
        return (points @ inverse[:, :2].T + inverse[:, 2]).round(3).tolist()
    return None


def fang_candidates(rgb, inverse, height):
    """입 패치에서 12점 입 윤곽과 별도로 끝이 뾰족한 후보를 찾는다."""
    white = ((rgb.min(2) > 205) & (np.ptp(rgb, axis=2) < 43)).astype(np.uint8)
    # 흰 피부 윤곽 안에 입과 이가 중첩되는 경우도 포함하고 구멍은 제외한다.
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    tips = {}
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x+w >= 192 or y+h >= 160 or h < 6 or cv2.contourArea(contour, oriented=True) > -18:
            continue
        polygon = cv2.approxPolyDP(contour, 1.6, True).reshape(-1, 2)
        for i, tip in enumerate(polygon):
            u, v = tip
            if not (28 <= u <= 164 and abs(u-96) > 18 and 58 <= v <= 80 + height*.30 + 4):
                continue
            a = polygon[i-1] - tip
            b = polygon[(i+1) % len(polygon)] - tip
            if max(a[1], b[1]) > -4 or a @ b < 0:
                continue
            # 입꼬리의 가로선과 가느다란 반사광은 덧니로 처리하지 않는다.
            if min(a[0], b[0]) > 1 or max(a[0], b[0]) < -1 or w*3 < h:
                continue
            if white[v-3:v+2, [u-7, u+7]].any():
                continue
            # 밝은 영역 바로 아래가 입 안의 더 어두운 색이어야 한다.
            if v+4 >= len(rgb) or rgb[v+3:v+5, u-1:u+2].mean() > 205:
                continue
            side = "left" if u < 96 else "right"
            if side not in tips or v > tips[side][1]:
                tips[side] = tip
    result = []
    for side, tip in sorted(tips.items()):
        x, y = inverse @ [*tip, 1]
        result.append({"side": side, "tip": [round(float(x), 2), round(float(y), 2)]})
    return result


def mouth_details(image, mouth):
    patch = mouth_patch(image, mouth)
    if patch is None:
        return None, []
    outline = refine_outline(*patch)
    def inside(pt):
        return 0 <= pt[0] < image.width and 0 <= pt[1] < image.height
    if outline and not all(map(inside, outline)):
        outline = None
    return outline, [f for f in fang_candidates(*patch) if inside(f["tip"])]
