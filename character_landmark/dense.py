"""원본 28점을 유지하고 얼굴마다 다른 곡선과 픽셀을 이용해 약한 라벨을 만든다."""
import cv2
import numpy as np

from . import ANCHORS58 as ANCHORS, COUNT58 as COUNT


def interpolation():
    # 각 행은 새 좌표를 만드는 원본 28점의 가중치다.
    matrix = np.zeros((COUNT, len(ANCHORS)), np.float32)
    matrix[ANCHORS] = np.eye(len(ANCHORS))

    def curve(indices, steps, closed=False):
        pts = matrix[indices]
        control = np.pad(pts, ((1, 2), (0, 0)), mode="wrap" if closed else "edge")
        for i, start in enumerate(indices if closed else indices[:-1]):
            a, b, c, d = control[i:i+4]
            for j in range(1, steps):
                t = j / steps
                matrix[start+j] = b + 0.5*t*((c-a) + t*((2*a-5*b+4*c-d) + t*(3*(b-c)+d-a)))

    curve([0, 4, 8, 12, 16], 4)
    curve([17, 19, 21], 2)
    curve([22, 24, 26], 2)
    curve([46, 49, 52, 55], 3, closed=True)
    for start, pupil in ((27, 43), (35, 44)):
        eye = matrix[start:start+8]
        # 눈 위·아래 사이에 두 모서리를 더한다.
        eye[3] = (eye[2]+eye[4])*0.5 + (eye[2]+eye[4]-eye[1]-eye[5])*0.08
        eye[7] = (eye[0]+eye[6])*0.5 + (eye[0]+eye[6]-eye[1]-eye[5])*0.08
        matrix[pupil] = eye.mean(0)
    return matrix


INTERPOLATION = interpolation()
EXTRA = np.array([i for i in range(COUNT) if i not in ANCHORS and i not in (43, 44)])
PREV = EXTRA - 1
NEXT = np.array([{34: 27, 42: 35, 57: 46}.get(i, i + 1) for i in EXTRA])


def align_contours(gray, xy):
    """곡선에 수직인 방향의 가까운 경계를 찾는다. 저대비 영역은 보간점을 유지한다."""
    tangent = xy[NEXT] - xy[PREV]
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1) / np.maximum(length, 1e-5)
    radius = np.minimum(length * .24, min(gray.shape) * .032)
    offsets = np.linspace(-1, 1, 9, dtype=np.float32)
    samples = xy[EXTRA, None] + (normal * radius)[:, None] * offsets[None, :, None]
    values = cv2.remap(gray, samples, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 턱과 눈썹은 어두운 획, 눈과 입은 색 경계에도 반응한다.
    v = values.astype(np.float32)
    edges = np.abs(v[:, 2:] - v[:, :-2])
    ink = np.maximum(v.mean(1, keepdims=True) - v[:, 1:-1], 0)
    score = (edges + ink) * (1 - offsets[1:-1]**2 * .6)
    strength = score.max(1)
    delta = offsets[1:-1][score.argmax(1)] * np.clip((strength-10)/45, 0, 1)
    xy[EXTRA] += normal * radius * delta[:, None]


def pupil_center(gray, eye):
    """눈 안쪽의 어두운 영역을 이용한 중심 근사. 눈이 감겼거나 대비가 낮으면 기하 중심."""
    center = eye.mean(0)
    width = np.linalg.norm(eye[3] - eye[7])
    if width < 2 or np.linalg.norm(eye[1] - eye[5]) < .16 * width:
        return center
    x, y, w, h = cv2.boundingRect(eye)
    x, y = max(0, x), max(0, y)
    region = gray[y:y+h, x:x+w]
    if not region.size:
        return center
    mask = np.zeros(region.shape, np.uint8)
    polygon = (center + .78*(eye-center) - [x, y]).round().astype(np.int32)
    cv2.fillPoly(mask, [polygon], 1)
    inside = region[mask != 0]
    if len(inside) < 4 or np.ptp(inside) < 20:
        return center
    weights = np.maximum(float(inside.mean()) - region.astype(np.float32), 0) * mask
    m = cv2.moments(weights)
    if not m["m00"]:
        return center
    dark = np.array([x + m["m10"]/m["m00"], y + m["m01"]/m["m00"]])
    return .35 * center + .65 * dark


def expand(rgb, original):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = np.array(gray.shape[::-1], dtype=np.float32)
    xy = (INTERPOLATION @ original) * size - .5
    align_contours(gray, xy)
    for start, pupil in ((27, 43), (35, 44)):
        xy[pupil] = pupil_center(gray, xy[start:start+8])
    points = np.clip((xy + .5) / size, 0, 1)
    points[ANCHORS] = original
    return points
