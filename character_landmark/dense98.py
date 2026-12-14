"""기존 58점을 보존하며 윤곽·홍채·코·입 안쪽 40점에 대한 약한 라벨 생성."""
import cv2
import numpy as np

from . import COMMON58, COUNT, COUNT58


CURVE = np.array([i for i in range(63) if i not in COMMON58])
RADIAL = np.array([64, 65, 66, 67, 69, 70, 71, 72, *range(90, 98)])
EXTRA = np.r_[CURVE, RADIAL]


def interpolation():
    m = np.zeros((COUNT, COUNT58), np.float32)
    m[COMMON58] = np.eye(COUNT58)
    m[CURVE] = .5 * (m[CURVE-1] + m[CURVE+1])
    for eye, iris in ((39, 63), (51, 68)):
        # 홍채는 중심, 위, 오른쪽, 아래, 왼쪽 순서다.
        dx = .22 * (m[eye+5] - m[eye+11])
        dy = .36 * (m[eye+8] - m[eye+2])
        m[iris+1:iris+5] = m[iris] + np.stack([-dy, dx, dy, -dx])
    # 코끝·콧대·왼쪽과 오른쪽 콧방울·아래. 코가 없는 그림에도 자세 기준만 둔다.
    bridge = .5 * (m[44] + m[62])
    width = .066 * (m[68] - m[63])
    m[74] = .55*m[73] + .45*bridge
    m[75] = m[73] - width
    m[76] = m[73] + width
    m[77] = .84*m[73] + .16*m[81]
    lip = m[78:90]
    ring = np.stack([lip[0], .5*(lip[1]+lip[2]), lip[3], .5*(lip[4]+lip[5]),
                     lip[6], .5*(lip[7]+lip[8]), lip[9], .5*(lip[10]+lip[11])])
    m[90:98] = .68*ring + .32*lip.mean(0)
    return m


INTERPOLATION98 = interpolation()


def expand98(rgb, points58):
    """윤곽선 근처의 명암 변화를 찾는다. 경계가 없으면 초기 기하 위치를 유지한다."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = np.array(gray.shape[::-1], np.float32)
    xy = (INTERPOLATION98 @ points58) * size - .5
    tangent = xy[CURVE+1] - xy[CURVE-1]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) * .22
    centers = np.repeat(np.stack([xy[63], xy[68], xy[78:90].mean(0)]), [4, 4, 8], axis=0)
    vectors = np.vstack([normal, (xy[RADIAL]-centers)*.35])
    vectors /= np.maximum(1, np.linalg.norm(vectors, axis=1, keepdims=True)/1.5)
    offsets = np.linspace(-1, 1, 9, dtype=np.float32)
    samples = xy[EXTRA, None] + vectors[:, None]*offsets[None, :, None]
    values = cv2.remap(gray, samples.astype(np.float32), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    strength = np.abs(values[:, 2:] - values[:, :-2]) * (1 - .55*offsets[1:-1]**2)
    delta = offsets[1:-1][strength.argmax(1)] * np.clip((strength.max(1)-8)/35, 0, 1)
    xy[EXTRA] += vectors * delta[:, None]
    out = np.clip((xy+.5)/size, 0, 1)
    out[COMMON58] = points58
    return out
