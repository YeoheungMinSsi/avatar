"""눈·눈썹의 자동 라벨을 원본의 가까운 윤곽선에 맞춘다."""
import cv2
import numpy as np


def dilated(mask, r):
    k = 2*max(1, int(round(r)))+1
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def refine_features(rgb, labels, points):
    """모델이 지목한 부위 근처의 획만 선택한다. 큰 머리카락은 흡수하지 않는다."""
    h, w = labels.shape
    for eye, brow in ((27, 17), (35, 22)):
        q = points[eye:eye+8]
        span = np.ptp(q, axis=0)
        width = max(span)
        if width < 14:
            continue
        lo = np.maximum(0, np.floor(np.minimum(q.min(0), points[brow:brow+5].min(0))-.34*width)).astype(int)
        hi = np.minimum([w,h], np.ceil(q.max(0)+.34*width)).astype(int)
        if min(hi-lo) <= 0:
            continue
        x, y = lo
        tile = labels[y:hi[1], x:hi[0]]
        colors = rgb[y:hi[1], x:hi[0]]
        skin = colors[tile == 1]
        if len(skin) < 24:
            continue
        tone = np.median(skin, axis=0)
        gray = cv2.cvtColor(colors, cv2.COLOR_RGB2GRAY)
        contrast = tone @ [.299, .587, .114] - gray
        support = np.zeros(tile.shape, np.uint8)
        cv2.fillConvexPoly(support, cv2.convexHull(np.rint(q-lo).astype(np.int32)), 1)
        seed = np.isin(tile, (3, 4)) & dilated(support, width*.14)
        if seed.sum() < width**2*.04:
            continue
        # 검은 아이라인과 속눈썹처럼 기존 눈의 경계에 이어진 획을 포함한다.
        near = dilated(seed, .27*width)
        dark = (contrast > 38) & near & (tile != 2)
        _, ids, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        rim = dilated(seed, .05*width)
        for idx in np.unique(ids[rim]):
            if idx == 0:
                continue
            part = ids == idx
            if stats[idx, cv2.CC_STAT_AREA] > seed.sum()*1.5 or (part & ~rim).sum() > .35*seed.sum():
                continue
            tile[part & (tile != 4)] = 3
        # 밝은 흰자/하이라이트를 구분할 만한 내부 색 차이가 없는 경우 홍채 후보를 제거한다.
        iris = (tile == 4) & seed
        if iris.any() and np.percentile(gray[iris], 20) > 218:
            tile[iris] = 3
        line = np.zeros_like(support)
        cv2.polylines(line, [np.rint(points[brow:brow+5]-lo).astype(np.int32)], False, 1,
                      max(3, round(.32*width)))
        old = (tile == 2) & (line != 0)
        ink = (line != 0) & (contrast > 30) & ~np.isin(tile, [3, 4])
        _, ids, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        if not old.any():
            continue
        hit = np.bincount(ids[old], minlength=len(stats))
        hit[0] = 0
        idx = hit.argmax()
        area = stats[idx, cv2.CC_STAT_AREA]
        if idx and hit[idx] > max(2, .12*old.sum()) and .005*width**2 < area < .18*width**2:
            tile[old & (contrast < 30)] = 1
            tile[ids == idx] = 2
