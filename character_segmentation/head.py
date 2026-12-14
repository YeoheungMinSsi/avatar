"""머리 분할에서 배경·목을 제외하고 머리카락, 귀 주변, 턱선을 남긴다."""
import cv2
import numpy as np

if "." in __package__:
    from ..character_landmark import as58
else:
    from character_landmark import as58

from .extract import predict_region
from .prepare_dataset import SIZE, head_square


def _edge_background(rgb, candidate, core):
    """바깥의 모델 배경에서 완만한 색 변화만 따라가 단색 배경의 오탐을 제거한다."""
    h, w = candidate.shape
    border = np.zeros((h, w), bool)
    border[[0, -1]] = True
    border[:, [0, -1]] = True
    edge = np.zeros((h+2, w+2), np.uint8)
    y, x = np.nonzero(border & ~candidate)
    for row, col in zip(y[::max(1, len(y)//48)], x[::max(1, len(y)//48)]):
        if edge[row+1, col+1]:
            continue
        cv2.floodFill(rgb, edge, (int(col), int(row)), 0, (5,)*3, (5,)*3,
                      cv2.FLOODFILL_MASK_ONLY | 4 | (1 << 8))
    outside = edge[1:-1, 1:-1] > 0
    if (outside & core).sum() > core.sum()*.12:
        outside.fill(False)
    return outside


def refine_head(rgb, labels, points, alpha):
    """큰 원본에서도 최초 한 번만 작은 작업 공간에서 경계를 맞춘다."""
    h, w = labels.shape
    ratio = min(1., 576/max(h, w))
    size = max(1, round(w*ratio)), max(1, round(h*ratio))
    img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    pred = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    opaque = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 12
    p = points*ratio
    axis = p[16]-p[0]
    span = max(1., float(np.linalg.norm(axis)))
    x, y = axis/span
    mid = (p[0]+p[16])*.5
    yy, xx = np.indices(pred.shape, dtype=np.float32)
    u = ((xx-mid[0])*x+(yy-mid[1])*y)/span
    v = ((yy-mid[1])*x-(xx-mid[0])*y)/span
    core = ((u/.34)**2+((v-.04)/.32)**2 < 1) & opaque
    ears = (((abs(u)-.5)/.145)**2+((v-.105)/.225)**2 < 1)
    keep = (pred == 1) | (pred == 2) | ((pred == 3) & ears)
    # 턱 바로 아래의 목과 옷은 머리카락 사이로 보이는 경우에도 제외한다.
    chin = ((p[8, 1]-mid[1])*x-(p[8, 0]-mid[0])*y)/span
    neck = (v > chin+.012) & (abs(u) < .22)
    keep = (keep | core) & opaque & ~neck
    outside = _edge_background(img, keep, core) | ~opaque | neck
    keep &= ~outside
    if keep.any() and (~keep).any():
        k = 2*int(max(1, round(span*.045)))+1
        far = cv2.dilate(keep.astype(np.uint8), np.ones((k, k), np.uint8)) == 0
        seeds = np.where(keep, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        seeds[far | outside] = cv2.GC_BGD
        seeds[core] = cv2.GC_FGD
        if (seeds == cv2.GC_BGD).sum() > 10 and core.sum() > 10:
            cv2.grabCut(img, seeds, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
            keep = (seeds & 1) > 0
    # 머리와 연결되지 않은 인접 캐릭터와 작은 조각을 제거한다.
    _, ids = cv2.connectedComponents(keep.astype(np.uint8))
    hit = np.bincount(ids[core], minlength=2)
    hit[0] = 0
    if hit.max() > 0:
        keep = ids == hit.argmax()
    elif not core.any():
        keep.fill(False)
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) != 0
    # 원본의 턱 안쪽은 표정 레이어가 움직일 때도 비어 있지 않아야 한다.
    jaw = np.zeros_like(pred)
    cv2.fillConvexPoly(jaw, cv2.convexHull(p[:17].round().astype(np.int32)), 1)
    keep |= (jaw > 0) & ~outside
    keep &= ~neck
    ear_skin = keep & ears & (pred == 3)
    uncertain = keep & ((pred == 0) | (pred == 3))
    pred[uncertain] = np.where(jaw[uncertain] != 0, 1, 2)
    pred[ear_skin] = 3
    pred[~keep] = 0
    result = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    result[alpha == 0] = 0
    return result


def head_region(model, rgb, original, landmarks, ensemble=True):
    points = as58(np.asarray(landmarks, np.float32))
    x, y, s = head_square(points[[0, 4, 8, 12, 16]])
    matrix = np.array([[s/SIZE, 0., x], [0., s/SIZE, y]])
    region = predict_region(model, rgb, matrix, ensemble=ensemble)
    if region is None:
        raise ValueError("머리 영역이 이미지 밖에 있습니다. --pick-face로 얼굴을 다시 선택하세요.")
    (x, y), labels = region
    h, w = labels.shape
    rect = np.s_[y:y+h, x:x+w]
    mask = refine_head(rgb[rect], labels, points-[x, y], original[rect][..., 3])
    return [x, y], mask
