"""마스크의 각 연결 성분과 구멍을 유지하는 픽셀 윤곽. 좌표는 (x, y)."""
import cv2
import numpy as np


def polygons(mask, count=None):
    curves, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    result = []
    for i, curve in enumerate(curves):
        if count is None:
            # 모서리를 보존하면서 직선 위의 중복 픽셀은 제거한다.
            xy = cv2.approxPolyDP(curve, .45, True)[:, 0]
        else:
            ids = np.arange(min(len(curve), count)) * len(curve) // min(len(curve), count)
            xy = curve[ids, 0]
        result.append({"parent": int(hierarchy[0, i, 3]), "xy": xy.tolist()})
    return result


def rasterize(curves, shape):
    output = np.zeros(shape, np.uint8)
    if curves:
        cv2.drawContours(output, [np.array(c["xy"], np.int32) for c in curves], -1, 1, cv2.FILLED)
    return output


def reconstruction_iou(masks):
    """분할 모델의 정확도와 분리해 같은 마스크를 점으로 재구성할 때의 손실을 비교한다."""
    rows = {}
    for count in (12, 24, 48, None):
        values, sizes = [], []
        for mask in masks:
            curves = polygons(mask, count)
            if not curves:
                continue
            rebuilt = rasterize(curves, mask.shape)
            values.append(float(np.sum(rebuilt & mask) / np.sum(rebuilt | mask)))
            sizes.extend(len(c["xy"]) for c in curves)
        if values:
            rows[str(count or "adaptive")] = dict(samples=len(values), mean_iou=float(np.mean(values)),
                                                   points_per_curve=float(np.mean(sizes)))
    return rows
