"""눈·입 영역의 공통 좌표. y는 기준 중심에서 현재 부위 폭으로 나눈 거리다."""
import numpy as np

from . import KNOTS

U = np.linspace(-1, 1, KNOTS, dtype=np.float32)
SPAN = 39.


def controls(e, part):
    if part == 2:
        return np.array([0, 0, 0, e.mouth, *e.corners, e.stretch, e.pucker], np.float32)
    if part == 0:
        return np.array([e.blink_l, e.cheek_l, e.squint_l, 0, 0, 0, 0, 0], np.float32)
    return np.array([e.blink_r, e.cheek_r, e.squint_r, 0, 0, 0, 0, 0], np.float32)


def sample_pair(x, top, bottom, center, width):
    xs = np.arange(len(top))
    at = float(x)+U*(.5*float(width))
    return ((np.stack([np.interp(at, xs, row) for row in (top, bottom)])-center)
            /max(1., float(width))).astype(np.float32)


def blend_lid(top, bottom, closed, arch, height, blink, cheek, squint):
    close = blink*blink*(3-2*blink)
    target = closed - arch*height*(.28*cheek+.11*squint)
    upper = top+close*(target-top)
    lower = bottom+close*(target-bottom)-(1-close)*height*.17*squint*arch
    return upper, lower


def features(rest, guide, control, eye):
    return np.concatenate((rest.ravel(), guide.ravel(), control, [float(eye)])).astype(np.float32)


def order_edges(y):
    """두 선이 교차하면 그 구간의 틈을 닫는다."""
    mid = y.mean(axis=-2, keepdims=True)
    return np.concatenate((np.minimum(y[..., :1, :], mid), np.maximum(y[..., 1:, :], mid)), axis=-2)
