"""원본 픽셀을 변경하지 않고 얼굴 부위별 마스크와 윤곽을 추출한다."""
import cv2
import numpy as np
import torch
from PIL import Image

from . import CLASSES
from .contours import polygons
from .model import inputs, predict_logits
from .prepare_dataset import SIZE, face_square
from .synthetic import teeth_profile

if "." in __package__:
    from ..character_landmark import as58, groups_for
else:
    from character_landmark import as58, groups_for


def mouth_matrix(mouth):
    left, top, right, bottom = mouth[::3]
    width = np.linalg.norm(right-left)
    if width < 2:
        return None, False
    axis = (right-left) / width
    down = np.array([-axis[1], axis[0]])
    height = float((bottom-top) @ down)
    center = (left+right+top+bottom)/4
    basis = np.column_stack((axis, down)) * (max(width, height)*1.6/SIZE)
    return np.column_stack((basis, center-basis @ [SIZE/2, SIZE/2])), width >= 16 and height > width*.115


@torch.inference_mode()
def predict_patch(model, rgb, ensemble=True):
    x = inputs(rgb[None], next(model.parameters()).device)
    return predict_logits(model, x, ensemble)[0].softmax(0).permute(1, 2, 0).cpu().numpy()


def predict_region(model, rgb, matrix, mouth=None, refined=False, ensemble=True):
    """네트워크 좌표를 원본으로 복원할 때 유효한 영역만 채널별로 처리한다."""
    corners = np.array([[0, 0], [0, SIZE], [SIZE, 0], [SIZE, SIZE]]) @ matrix[:, :2].T + matrix[:, 2]
    lo = np.maximum(0, np.floor(corners.min(0)).astype(int))
    hi = np.minimum(rgb.shape[:2][::-1], np.ceil(corners.max(0)).astype(int))
    w, h = (hi-lo).tolist()
    if min(w, h) <= 0:
        return None
    patch = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                           borderValue=(114, 114, 114))
    if mouth is not None:
        forward = cv2.invertAffineTransform(matrix)
        xy = np.rint(mouth @ forward[:, :2].T + forward[:, 2]).astype(np.int32)
        support = cv2.fillPoly(np.zeros((SIZE, SIZE), np.uint8), [xy], 1)
        margin = 2 if refined else 5
        support = cv2.dilate(support, np.ones((2*margin+1,)*2, np.uint8))
        # 합성 훈련 패치와 달리 원본에는 눈·옷·머리카락이 인접할 수 있다.
        patch[support == 0] = (255, 235, 215)
    probs = predict_patch(model, patch, ensemble)
    if mouth is not None:
        probs[support == 0] = [1, 0, 0, 0, 0, 0]
    local = matrix.copy()
    local[:, 2] -= lo
    labels = np.zeros((h, w), np.uint8)
    best = np.zeros((h, w), np.float32)
    for i, channel in enumerate(probs.transpose(2, 0, 1)):
        score = cv2.warpAffine(channel, local, (w, h))
        labels[score > best] = i
        np.maximum(best, score, out=best)
    return lo.tolist(), labels


def segment(rgb, face, models, *, ensemble=True):
    points = as58(np.asarray(face["points"], dtype=np.float32))
    lip = slice(*groups_for(len(face["points"]))["mouth"])
    x, y, s = face_square(points[[0, 4, 8, 12, 16]])
    transform = np.array([[s/SIZE, 0., x], [0., s/SIZE, y]])
    regions = {"face": predict_region(models["face"], rgb, transform, ensemble=ensemble)}
    if regions["face"]:
        offset, base = regions["face"]
        # 머리카락과 의상 위에 생긴 고립된 피부 조각을 제거한다.
        _, ids, stats, _ = cv2.connectedComponentsWithStats((base != 0).astype(np.uint8))
        base[stats[ids, cv2.CC_STAT_AREA] < base.size*.001] = 0
    matrix, opened = mouth_matrix(points[46:])
    if matrix is not None and all(face["active"][lip]):
        region = predict_region(models["mouth"], rgb, matrix, points[46:], "mouth_before_refinement" in face,
                                ensemble=ensemble)
        if region:
            origin, labels = region
            if not opened:
                labels[labels > 1] = 0
            # 입 중앙에서 떨어진 머리카락, 옷 등의 조각은 제거한다.
            _, ids, stats, centers = cv2.connectedComponentsWithStats((labels > 0).astype(np.uint8))
            if len(stats) > 1:
                center = points[46:].mean(0) - origin
                distances = np.linalg.norm(centers[1:] - center, axis=1)
                scores = stats[1:, cv2.CC_STAT_AREA] / (1 + distances**2 / (labels.shape[0]*.15)**2)
                keep = scores.argmax()+1
                if distances[keep-1] > .3*max(labels.shape):
                    labels.fill(0)
                else:
                    labels[ids != keep] = 0
            if opened:
                x, y = origin
                clean_teeth(rgb[y:y+labels.shape[0], x:x+labels.shape[1]], labels)
                if regions["face"] and (labels > 1).any():
                    # 입 전용 모델 결과를 얼굴 마스크에도 동일한 원본 좌표로 반영한다.
                    ys, xs = np.nonzero(labels)
                    ys += y-offset[1]
                    xs += x-offset[0]
                    valid = (xs >= 0) & (xs < base.shape[1]) & (ys >= 0) & (ys < base.shape[0])
                    if valid.any():
                        base[base == 5] = 1
                        base[ys[valid], xs[valid]] = 5
            regions["mouth"] = (origin, labels)
    return {k: v for k, v in regions.items() if v is not None}


def clean_teeth(crop, labels):
    """피부나 검은 선을 치아로 내보내지 않도록 밝은 원본 픽셀과 비교한다."""
    # 입 밖 피부와 구별되지 않는 회색 바탕을 혀로 잘못 채우지 않는다.
    tongue = labels == 3
    if tongue.any():
        rim = cv2.dilate((labels > 0).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        rim &= labels == 0
        if rim.any():
            outside = np.median(crop[rim], axis=0)
            inside = np.median(crop[tongue], axis=0)
            if np.linalg.norm(outside-inside) < 20:
                labels[tongue] = 0
    teeth = labels >= 4
    if not teeth.any():
        return
    light = (crop.min(2) >= 158) & (np.ptp(crop, axis=2) < 55)
    labels[teeth & ~light] = 1
    # 작은 얼굴의 뾰족한 이는 몇 픽셀밖에 안 된다. 검출된 치열 부근에서
    # 짙은 선에 둘러싸인 작은 밝은 성분을 원본 해상도로 복구한다.
    if max(labels.shape) < 160:
        _, ids, stats, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8))
        near = cv2.dilate((labels > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        upper = cv2.dilate((labels == 4).astype(np.uint8), np.ones((17, 17), np.uint8))
        lower = cv2.dilate((labels == 5).astype(np.uint8), np.ones((17, 17), np.uint8))
        for index in np.unique(ids[near != 0]):
            if not index or not 2 <= stats[index, cv2.CC_STAT_AREA] <= labels.size*.01:
                continue
            component = ids == index
            border = cv2.dilate(component.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~component
            if not border.any() or crop[border].mean() > 115:
                continue
            if upper[component].any() and not lower[component].any():
                labels[component] = 4
            elif lower[component].any() and not upper[component].any():
                labels[component] = 5
    for part in (4, 5):
        _, ids, stats, _ = cv2.connectedComponentsWithStats((labels == part).astype(np.uint8))
        labels[(ids != 0) & (stats[ids, cv2.CC_STAT_AREA] < max(2, .00035*labels.size))] = 1


def export_region(task, region, original, folder):
    (x, y), labels = region
    h, w = labels.shape
    crop = original[y:y+h, x:x+w]
    labels[crop[..., 3] == 0] = 0
    Image.fromarray(labels).save(folder / f"{task}_labels.png")
    parts = {}
    for idx, name in enumerate(CLASSES[task][1:], 1):
        mask = labels == idx
        if not mask.any():
            continue
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[mask] = crop[mask]
        filename = f"{task}_{name}.png"
        Image.fromarray(rgba).save(folder / filename)
        curves = polygons(mask)
        for curve in curves:
            curve["xy"] = (np.asarray(curve["xy"])+[x,y]).tolist()
        parts[name] = dict(file=filename, pixels=int(mask.sum()), contours=curves)
    return dict(origin=[x,y], size=[w,h], classes=CLASSES[task], parts=parts)


def teeth_template(style, count=9):
    """입을 다문 캐릭터에 사용할 선택형 윗니·아랫니 RGBA 예시. 실제 검출과 분리한다."""
    y, x = np.mgrid[:160, :320]
    u = (x-160)/150
    arc = np.sqrt(np.maximum(0, 1-u**2))
    top, bottom = 80-65*arc, 80+65*arc
    depth = min(40, 260/count) if style == "shark" else 37
    upper = top + 19*arc + teeth_profile(u, style, count)*depth
    lower = bottom - 14*arc
    if style == "shark":
        lower -= teeth_profile(u, style, count)*depth*.8
    result = {}
    for name, mask in (("upper_teeth", (y >= top) & (y <= upper) & (y < 80)),
                       ("lower_teeth", (y <= bottom) & (y >= lower) & (y > 80))):
        rgba = np.zeros((160, 320, 4), np.uint8)
        rgba[mask & (np.abs(u)<1)] = (255, 251, 241, 255)
        result[name] = Image.fromarray(rgba)
    return result
