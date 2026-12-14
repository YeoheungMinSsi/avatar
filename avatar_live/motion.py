"""98점을 얼굴 크기에 무관한 표정과 기준 자세 대비 회전으로 변환한다."""
from dataclasses import dataclass, astuple, fields
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Expression:
    # blink, mouth는 0~1. smile, brow, gaze는 -1~1. 각도는 도 단위.
    blink_l: float = 0.
    blink_r: float = 0.
    mouth: float = 0.
    smile: float = 0.
    brow_l: float = 0.
    brow_r: float = 0.
    gaze_x: float = 0.
    gaze_y: float = 0.
    yaw: float = 0.
    pitch: float = 0.
    roll: float = 0.
    # 화면 기준의 좌우 제어. 기존 11개 인자의 위치는 보존한다.
    wide_l: float = 0.
    wide_r: float = 0.
    squint_l: float = 0.
    squint_r: float = 0.
    brow_tilt_l: float = 0.
    brow_tilt_r: float = 0.
    corner_l: float = 0.
    corner_r: float = 0.
    stretch: float = 0.
    pucker: float = 0.
    jaw: float = 0.
    jaw_shift: float = 0.
    upper_lip: float = 0.
    lower_lip: float = 0.
    cheek_l: float = 0.
    cheek_r: float = 0.

    @property
    def corners(self):
        if self.corner_l or self.corner_r:
            return self.corner_l, self.corner_r
        return self.smile, self.smile


# 화면 좌표계에서 z가 커질수록 카메라에서 멀어진다. 절대 각도 대신
# 같은 사람의 정면 자세에 대한 변화량만 사용한다.
# 턱과 입꼬리는 발화만으로도 크게 움직인다. 눈 양 끝과 콧대·코 주변만 사용한다.
POSE_IDS = [54, 60, 72, 64, 68, 51, 52, 53, 55, 59]
FACE_3D = np.array([[0, 0, 0], [-44, -34, 32], [44, -34, 32],
                    [-16, -34, 25], [16, -34, 25], [0, -34, 22], [0, -23, 14],
                    [0, -11, 6], [-15, 5, 15], [15, 5, 15]], dtype=np.float64)


# 각 관측점의 카메라 광선을 기준 얼굴의 부위별 깊이 평면과 교차시킨다.
# 눈 윤곽은 양 끝의 깊이를 보간해 고개를 돌릴 때 먼 눈이 커지는 오차를 줄인다.
DEPTH = np.full(98, 23.)
DEPTH[16] = 22.
DEPTH[33:51] = 26.
DEPTH[55:60] = [15, 10, 9, 10, 15]
DEPTH[60:68] = [32, 30, 28, 26, 25, 26, 28, 30]
DEPTH[68:76] = [25, 26, 28, 30, 32, 30, 28, 26]
DEPTH[96:] = 28.
DEPTH[POSE_IDS] = FACE_3D[:, 2]


def pose(points, frame_size, *, frontal=None):
    axis = points[72]-points[60]
    roll = math.degrees(math.atan2(axis[1], axis[0]))
    if np.linalg.norm(points[59]-points[55]) < .04*np.linalg.norm(axis):
        # 콧방울이 겹친 불완전한 좌표에서는 측정 가능한 기울기만 사용한다.
        return 0., 0., roll
    w, h = frame_size
    f = float(max(w, h))
    camera = np.array([[f, 0., w/2], [0., f, h/2], [0., 0., 1.]])
    try:
        ok, rv, tv = cv2.solvePnP(FACE_3D, points[POSE_IDS], camera, None, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not ok or tv[2, 0] <= 0:
        return None
    rot = cv2.Rodrigues(rv)[0]
    # 코가 향하는 방향. 오른쪽, 아래, 시계 방향이 각각 양수다.
    yaw = math.degrees(math.atan2(-rot[0, 2], rot[2, 2]))
    pitch = math.degrees(math.asin(float(np.clip(-rot[1, 2], -1, 1))))
    if frontal is not None and abs(yaw) < 65 and abs(pitch) < 55:
        rays = np.column_stack(((points-camera[:2, 2])/f, np.ones(len(points)))) @ rot
        origin = -tv.ravel() @ rot
        if rays[:, 2].min() > .22:
            depth = (DEPTH-origin[2])/rays[:, 2]
            frontal[:] = origin[:2]+rays[:, :2]*depth[:, None]
    return yaw, pitch, roll


def measure(points, frame_size):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (98, 2) or not np.isfinite(p).all():
        return None
    axis = p[72]-p[60]
    scale = np.linalg.norm(axis)
    if scale < 8:
        return None
    aligned = p.copy()
    angles = pose(p, frame_size, frontal=aligned)
    if angles is None or not np.isfinite(angles).all() or abs(angles[0]) > 80:
        return None
    axis = aligned[72]-aligned[60]
    scale = np.linalg.norm(axis)
    if scale < 1e-4:
        return None
    x, y = axis / scale
    p = (aligned-aligned[60]) @ np.array([[x, -y], [y, x]]) / scale
    eyes, brows, gaze, slopes, lower = [], [], [], [], []
    for eye, brow, pupil in ((60, 33, 96), (68, 42, 97)):
        q = p[eye:eye+8]
        width = np.linalg.norm(q[0]-q[4])
        if width < .08:
            return None
        center = (q[0]+q[4])/2
        gap = np.mean(q[[7, 6, 5], 1] - q[1:4, 1])/width
        eyes.append(gap)
        brows.append(center[1]-p[brow:brow+9, 1].mean())
        # 양쪽 모두 눈썹 바깥쪽이 올라갈 때 양수다.
        slope = p[brow+4, 1] - p[brow, 1]
        slopes.append(slope if eye == 60 else -slope)
        lower.append((q[6, 1]-center[1])/width)
        if gap > .12:
            gaze.append((p[pupil]-center)/width)
    width = max(.2, p[82, 0]-p[76, 0])
    opened = max(0., float(np.mean(p[[95, 94, 93], 1]-p[89:92, 1])))
    # 코 아래를 기준으로 좌우 입꼬리를 독립적으로 잰다.
    corners = p[57, 1]-p[[76, 82], 1]
    chin = p[16]-p[57]
    lips = [p[57, 1]-p[79, 1], p[85, 1]-p[57, 1]]
    look = np.mean(gaze, axis=0) if gaze else (0., 0.)
    return np.array([*eyes, opened, width, *brows, *look, *angles, *corners,
                     *slopes, *lower, *chin, *lips])


def _signed(value, dead, span):
    """중립 근처의 작은 오차를 제외하고 나머지를 연속적인 -1~1 값으로 바꾼다."""
    return np.sign(value)*np.clip((np.abs(value)-dead)/span, 0, 1)


def expression(now, neutral):
    delta = now - neutral
    # 눈꺼풀은 개인별 뜬눈 크기에 비례하도록 정규화한다.
    eye_change = delta[:2]/np.maximum(neutral[:2], .13)
    blink = np.clip((-eye_change-.13)/.58, 0, 1)
    wide = np.clip((eye_change-.08)/.42, 0, 1)
    # 입을 오므릴 때 입 높이까지 커지지 않게 기준 폭으로 정규화한다.
    width = max(.2, neutral[3])
    mouth = np.clip((delta[2]/width-.012)/.37, 0, 1)
    parts = np.clip(delta[4:8] / [.085, .085, .14, .10], -1, 1)
    if blink.min() > .65:
        parts[2:] = 0.
    angles = (delta[8:11]+180) % 360 - 180
    limits = np.array([38, 28, 30])
    corners = _signed((delta[11:13]+.25*max(0., delta[2]))/width, .02, .14)
    tilt = _signed(delta[13:15], .01, .075)
    squint = np.clip((-delta[15:17]-.02)/.125, 0, 1)*(1-blink)
    cheeks = np.clip(.75*np.maximum(corners, 0)+.45*squint, 0, 1)
    shape = _signed(delta[3]/width, .035, .24)
    jaw = np.clip((delta[18]-.018)/.16, 0, 1)
    shift = _signed(delta[17], .025, .14)
    lips = _signed(delta[19:21]/width, .02, .20)
    yaw, pitch, roll = np.clip(angles, -limits, limits)
    return Expression(
        blink_l=blink[0], blink_r=blink[1], mouth=mouth, smile=corners.mean(),
        brow_l=parts[0], brow_r=parts[1], gaze_x=parts[2], gaze_y=parts[3],
        yaw=yaw, pitch=pitch, roll=roll, wide_l=wide[0], wide_r=wide[1],
        squint_l=squint[0], squint_r=squint[1], brow_tilt_l=tilt[0], brow_tilt_r=tilt[1],
        corner_l=corners[0], corner_r=corners[1], stretch=max(0., shape), pucker=max(0., -shape),
        jaw=jaw, jaw_shift=shift, upper_lip=lips[0], lower_lip=lips[1],
        cheek_l=cheeks[0], cheek_r=cheeks[1])


DEFAULT_LIMITS = (35., 25., 35.)
# 제어값마다 단위가 다르다. 각도는 도, 나머지는 정규화한 표정 강도다.
_RANGE = np.array([{"yaw": 32., "pitch": 24., "roll": 32., "blink_l": .6, "blink_r": .6,
                    "mouth": .75}.get(f.name, 1.) for f in fields(Expression)])


class Motion:
    def __init__(self, calibration=15, smooth=.55, *, adaptive=True, hold=.12, limits=DEFAULT_LIMITS):
        self.calibration = calibration
        self.smooth = smooth
        self.adaptive = adaptive
        self.hold = hold
        self.limits = np.asarray(limits, dtype=float)
        self.reset()

    def reset(self):
        self.samples = []
        self.neutral = None
        self.current = Expression()
        self.lost = 0.
        self.limited = False
        self.placement = None
        self.last_safe = None
        self._clear_velocity()

    def _clear_velocity(self):
        self.previous_target = None
        self.velocity = np.zeros_like(_RANGE)
        self.fast = np.zeros_like(_RANGE)

    @property
    def holding(self):
        return 0 < self.lost < self.hold and self.last_safe is not None

    def _response(self, old, new, dt):
        # 작은 왕복 잡음은 부호가 상쇄되게 속도를 먼저 저역 통과시킨다.
        # 의도적인 빠른 움직임은 기존 응답 속도로 돌아가 짧은 발음과 깜빡임을 놓치지 않는다.
        dt = max(dt, 1/240)
        factor = np.ones_like(new)
        if self.adaptive and self.smooth and not self.lost:
            prev = old if self.previous_target is None else self.previous_target
            velocity = (new-prev)/(_RANGE*dt)
            self.velocity += (1-math.exp(-dt*12))*(velocity-self.velocity)
            self.previous_target = new.copy()
            speed = np.maximum(abs(self.velocity)/3., abs(new-old)/(_RANGE*.2))
            t = np.clip((speed-.15)/.85, 0., 1.)
            # 동작 정점에서 속도가 0이 되어도 갑자기 제동하지 않는다.
            self.fast = np.maximum(t*t*(3-2*t), self.fast*math.exp(-dt/.11))
            factor = .23+.77*self.fast
        factor[:2] *= 2
        return 1-self.smooth**(30*dt*factor)

    def _outside(self, values):
        angles = values[8:11]
        delta = angles if self.neutral is None else (angles-self.neutral[8:11]+180)%360-180
        # 경계에서 매 프레임 잠금과 해제가 반복되지 않도록 복귀 시 5도 여유를 둔다.
        margin = 5. if self.limited else 0.
        return bool((np.abs(delta) >= self.limits-margin).any()
                    or (np.abs(angles) >= np.array([60., 50., 60.])-margin).any())

    def step(self, points, frame_size, dt):
        values = measure(points, frame_size) if points is not None else None
        self.placement = None
        if values is None:
            if self.lost+dt >= self.hold:
                self.limited = False
        else:
            self.limited = self._outside(values)
            if self.limited:
                if self.neutral is not None and self.last_safe is not None:
                    # 마지막 안전한 형태·크기·방향을 고정하고 눈 중심의 평행 이동만 허용한다.
                    ids = [60, 64, 68, 72]
                    shift = (np.asarray(points)[ids]-self.last_safe[ids]).mean(0)
                    self.placement = self.last_safe+shift
                    self.lost = 0.
                    self._clear_velocity()
                    return self.current
                # 지나치게 돌아간 최초 프레임은 무표정 기준에 넣지 않는다.
                values = None
        if values is None:
            self.lost += dt
            if self.holding:
                return self.current
            self.samples.clear()
            self.last_safe = None
            self._clear_velocity()
            target = Expression()
        else:
            self.lost = 0.
            self.last_safe = self.placement = np.asarray(points, np.float64).copy()
            if self.neutral is None:
                self.samples.append(values)
                if len(self.samples) < self.calibration:
                    return self.current
                self.neutral = np.median(self.samples, axis=0)
                self.samples.clear()
            target = expression(values, self.neutral)
        # 30fps 기준 반응 속도를 유지하고 짧은 눈 깜빡임은 더 빠르게 반영한다.
        old, new = np.array(astuple(self.current)), np.array(astuple(target))
        blend = self._response(old, new, dt)
        if not self.lost and min(target.blink_l, target.blink_r) > .65:
            blend[6:8] = 0.  # 눈을 감았을 때 마지막으로 신뢰한 시선을 유지한다.
        self.current = Expression(*(old + blend*(new-old)))
        return self.current


def demo_expression(t):
    """카메라 없이 6초 동안 양쪽 눈, 시선, 눈썹, 입, 회전을 점검한다."""
    t %= 6
    def pulse(center, radius):
        return .5+.5*math.cos(math.pi*min(1, abs(t-center)/radius))
    blink = pulse(.65, .20)
    turn = pulse(4.5, 1.45)
    return Expression(blink+pulse(1.45, .3), blink, pulse(2.7, .9), pulse(2.3, 1.35),
                      pulse(1.4, .55), pulse(2.75, .8), .8*pulse(1.25, .9)-.8*turn,
                      -.5*pulse(2.75, .8), 25*turn, -16*pulse(5.2, .75), -9*turn)
