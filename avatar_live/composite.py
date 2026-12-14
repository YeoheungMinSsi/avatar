"""사람의 눈·코·입·턱에 캐릭터의 얼굴만 맞춘다. 입력과 출력 프레임은 BGR."""
import math

import cv2
import numpy as np


def _profile(jaw, eyes, nose, mouth):
    """눈높이를 기준으로 위와 아래를 나눠 얼굴 외곽과 중심선을 만든다."""
    chin = jaw[len(jaw)//2]
    half = (jaw[-1, 0]-jaw[0, 0])*.5
    if half < 5 or chin[1]-eyes[1] < 5:
        raise ValueError("눈과 턱 위치를 확인할 수 없습니다.")
    mid = (jaw[0, 0]+jaw[-1, 0])*.5
    bottom = max(chin[1], jaw[:, 1].max())
    # WFLW와 캐릭터 모델에는 이마 위쪽의 점이 없어 관자놀이에서 타원으로 닫는다.
    top = eyes[1] - min(1.02*half, (bottom-eyes[1])*1.12)
    theta = np.linspace(0, np.pi, 41)
    forehead = np.column_stack((mid+half*np.cos(theta),
                                eyes[1]-(eyes[1]-top)*np.sin(theta)))
    outline = cv2.convexHull(np.vstack((jaw, forehead)).astype(np.float32))[:, 0]
    # 턱과 이마의 각 높이에서 좌우 외곽을 보간한다. 양쪽 끝은 한 점으로 수렴한다.
    outline = np.roll(outline, -outline[:, 1].argmin(), axis=0)
    end = outline[:, 1].argmax()
    sides = (outline[:end+1], np.vstack((outline[0], outline[:end-1:-1])))
    levels = np.array([top, eyes[1], np.clip(mouth[1], eyes[1]+.31*(bottom-eyes[1]),
                                              eyes[1]+.79*(bottom-eyes[1])), bottom])
    center = np.array([mid, eyes[0], .65*mouth[0]+.35*nose[0], chin[0]])
    return levels, center, sides


def _sections(profile, y):
    levels, center, sides = profile
    a, b = (np.interp(y, edge[:, 1], edge[:, 0]) for edge in sides)
    left, right = np.minimum(a, b), np.maximum(a, b)
    middle = np.interp(y, levels, center)
    middle = np.clip(middle, left+.22*(right-left), right-.22*(right-left))
    return np.column_stack((left, middle, right)).astype(np.float32)


def _smooth_sections(rows, width):
    return cv2.GaussianBlur(rows[:, None, :], (1, 0), sigmaX=width, sigmaY=width)[:, 0, :]


def searching_frame(frame):
    """추적이 끊겼을 때 얼굴이 순간적으로 드러나지 않도록 전체를 흐린다."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (12, max(1, round(12*h/w))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (5, 5), 1.2), (w, h), interpolation=cv2.INTER_LINEAR)


def placement_keep(smooth, dt, displacement, release):
    """한 프레임의 작은 위치 흔들림은 줄이고 큰 이동은 지연 없이 따라간다."""
    frames = max(.125, 30*dt)
    speed = displacement/frames
    rate = .35+.65*min(1., speed/.016)
    return smooth**(frames*rate)*max(0., 1-displacement/release)


class StableOutput:
    """짧은 누락은 이미 합성한 프레임으로 덮고, 만료되면 기존 흐림 처리를 사용한다."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.held = False

    def apply(self, swap, frame, motion, dt):
        self.held = motion.holding and self.last is not None and self.last.shape == frame.shape
        if self.held:
            return self.last
        result = swap.apply(frame, motion.placement, motion.current, dt)
        self.last = result if motion.placement is not None and swap.last is not None else None
        return result


class FaceComposite:
    def __init__(self, avatar, scale=1.06, smooth=.55):
        self.avatar = avatar
        p = avatar.points
        self.source = _profile(p[:17], p[27:43].mean(0), p[45], p[[46, 52]].mean(0))
        self.scale = scale
        self.smooth = smooth
        self.last = None

    def reset(self):
        self.last = None

    def _stabilize(self, points, dt):
        # 고개를 빠르게 옮길 때 마스크가 따라오지 못하는 현상을 줄인다.
        if self.last is not None:
            width = max(1., np.linalg.norm(points[32]-points[0]))
            displacement = np.median(np.linalg.norm(points[:33]-self.last[:33], axis=1))/width
            keep = placement_keep(self.smooth, dt, displacement, .065)
            points = points + keep*(self.last-points)
        self.last = points
        return points

    def apply(self, frame, points, expression, dt=1/30):
        """원본을 변경하지 않고 그 프레임에서 얼굴이 차지하는 영역만 처리한다."""
        if points is None or np.shape(points) != (98, 2) or not np.isfinite(points).all():
            self.last = None
            return searching_frame(frame)
        p = self._stabilize(np.asarray(points, np.float64), dt)
        eyes = p[[60, 64, 68, 72]].mean(0)
        axis = p[72]-p[60]
        length = np.linalg.norm(axis)
        if length < 8:
            self.last = None
            return searching_frame(frame)
        cos, sin = axis / length
        rotation = np.array([[cos, -sin], [sin, cos]])
        aligned = (p-eyes) @ rotation
        try:
            dest = _profile(aligned[:33], np.zeros(2), aligned[54], aligned[[76, 82]].mean(0))
        except ValueError:
            self.last = None
            return searching_frame(frame)
        levels = dest[0]
        height, width = frame.shape[:2]
        if levels[-1]-levels[0] > 3*max(height, width):
            self.reset()
            return searching_frame(frame)
        # 1차원 단면을 만들고, 카메라 픽셀을 얼굴 좌표로 역투영해 회전 시 빈틈을 피한다.
        start = math.floor(levels[0])-1
        rows = np.arange(start, math.ceil(levels[-1])+2, dtype=np.float32)
        src_y = np.interp(rows, levels, self.source[0]).astype(np.float32)
        sigma = max(.8, len(rows)*.012)
        src = _smooth_sections(_sections(self.source, src_y), sigma)
        dst = _smooth_sections(_sections(dest, rows), sigma)
        corners = np.array([[x, y] for x in (dst[:, 0].min(), dst[:, 2].max())
                            for y in (levels[0], levels[-1])])
        corners = eyes + self.scale * (corners @ rotation.T)
        pad = max(2, round(.025*len(rows)))
        x0, y0 = np.maximum(0, np.floor(corners.min(0)).astype(int)-pad)
        x1, y1 = np.minimum([width, height], np.ceil(corners.max(0)).astype(int)+pad)
        if x1 <= x0 or y1 <= y0:
            self.reset()
            return searching_frame(frame)
        # 큰 얼굴도 좌표 변환은 작은 격자에서 구한다. 색은 원래 해상도로 한 번만 샘플링한다.
        w, h = int(x1-x0), int(y1-y0)
        step = max(1., max(w, h)/320)
        gw, gh = max(1, round(w/step)), max(1, round(h/step))
        x = ((np.arange(gw, dtype=np.float32)[None, :]+.5)*(w/gw)+float(x0-eyes[0]-.5))/self.scale
        y = ((np.arange(gh, dtype=np.float32)[:, None]+.5)*(h/gh)+float(y0-eyes[1]-.5))/self.scale
        u = float(cos)*x+float(sin)*y
        v = -float(sin)*x+float(cos)*y
        valid = (v >= float(levels[0])) & (v <= float(levels[-1]))
        idx = v-start
        zeros = np.zeros_like(idx)

        def lookup(values):
            return cv2.split(cv2.remap(values[None], idx, zeros, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE))

        left, mid, right = lookup(dst)
        valid &= (u >= left) & (u <= right)
        if not valid.any():
            self.reset()
            return searching_frame(frame)
        du = u-mid
        ratio = du/np.maximum(1., np.where(du < 0, mid-left, right-mid))
        a, b, c, map_y = lookup(np.column_stack((src, src_y)))
        map_x = b+ratio*np.where(du < 0, b-a, c-b)
        # 경계는 마스크 내부로만 부드럽게 처리해 원본 캐릭터 배경이 번지지 않게 한다.
        feather = max(1.5, .024*len(rows)*self.scale/step)
        edge = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
        weight = np.minimum(edge/feather, 1.)
        if self.avatar.mesh:
            map_x, map_y = self.avatar.mesh.inverse(map_x, map_y, expression)
        if step > 1:
            map_x, map_y, weight = (cv2.resize(channel, (w, h)) for channel in (map_x, map_y, weight))
        alpha = cv2.remap(self.avatar.alpha, map_x, map_y, cv2.INTER_LINEAR)
        weight *= alpha.astype(np.float32)/255
        if not weight.any():
            self.reset()
            return searching_frame(frame)
        rgb = self.avatar.render(expression, posed=False)
        pixels = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
        out = frame.copy()
        region = out[y0:y1, x0:x1]
        region[:] = cv2.blendLinear(region, cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), 1.-weight, weight)
        return out
