"""원본의 머리 실루엣을 유지하면서 깊이, 회전, 머리카락의 관성과 목 그림자를 적용한다."""
import math

import cv2
import numpy as np

from .composite import placement_keep, searching_frame
from .depth import DepthLayers


class HairMotion:
    """회전과 이동 속도에 따라 흔들리고 정지하면 제자리로 돌아오는 감쇠 스프링."""
    def __init__(self):
        self.previous = None
        self.offset = self.velocity = 0.

    def step(self, position, dt):
        position = float(position)
        dt = min(.1, max(1/240, dt))
        speed = 0. if self.previous is None else (position-self.previous)/dt
        self.previous = position
        force = max(-1., min(1., -speed*.25))
        steps = math.ceil(dt*120)
        for _ in range(steps):
            self.velocity += (130*(force-self.offset)-13*self.velocity)*dt/steps
            self.offset += self.velocity*dt/steps
        return max(-1., min(1., self.offset))


class HeadRig:
    def __init__(self, avatar, hair_motion=True):
        self.avatar = avatar
        self.hair_motion = hair_motion
        self.spring = HairMotion()
        self.size = avatar.size
        self.width = avatar.span
        if self.width < 8 or avatar.head is None:
            raise ValueError("머리 전체 분할이 필요합니다. 얼굴 범위를 다시 선택하세요.")
        self.pivot = (avatar.points[0]+avatar.points[16])*.5
        self.chin = avatar.points[8]
        # 가장자리의 단일 픽셀 돌기만 다듬고 PNG의 원본 투명도는 유지한다.
        inside = (avatar.head > 0).astype(np.uint8)
        k = 2*max(1, round(self.width*.005))+1
        inside = cv2.morphologyEx(inside, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if not inside.any():
            raise ValueError("머리 마스크가 너무 작습니다. --pick-face로 범위를 다시 지정하세요.")
        smooth = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), max(.65, self.width*.004))
        self.alpha = np.clip((smooth-.49)*2.1, 0, 1) * (avatar.alpha.astype(np.float32)/255)
        pixels = avatar.rgb[(avatar.head == 1) & (avatar.alpha > 220)]
        self.skin = np.median(pixels, axis=0)[::-1].astype(np.float32) if len(pixels) else None
        self.top = float(np.nonzero(inside)[0].min())
        # 3차원 머리 표면의 상대 깊이. 모서리의 기울기를 제한해 뒤집힘을 줄인다.
        n = min(192, self.size)
        self.grid = n
        xy = (np.arange(n, dtype=np.float32)+.5)*(self.size/n)-.5
        self.x, self.y = np.meshgrid(xy, xy)
        self.x = (self.x-float(self.pivot[0]))/self.width
        self.y = (self.y-float(self.pivot[1]))/self.width
        hair = cv2.resize((avatar.head == 2).astype(np.float32), (n,n), interpolation=cv2.INTER_AREA)
        ends = np.clip((self.y+.28)*1.8, .0, 1.) * np.clip((abs(self.x)-.15)*4., .1, 1.)
        self.flow = cv2.GaussianBlur(hair*ends, (0, 0), max(1., n*.022))
        self.jaw = cv2.resize(avatar.jaw, (n,n))
        self.layers = None
        if avatar.depth_layers and (avatar.head == 2).any() and (avatar.head == 1).any():
            self.layers = DepthLayers(avatar, self.pivot, self.x, self.y)

    def project(self, expression, dt, movement=0.):
        """화면에서 볼록한 얼굴 표면으로 역투영한다. 캔버스 평면의 회전은 합성 시 적용한다."""
        yaw = math.radians(float(expression.yaw)*.80)
        pitch = math.radians(float(expression.pitch)*.85)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        swing = self.spring.step(movement+yaw+.65*math.radians(expression.roll), dt) if self.hair_motion else 0.
        x0 = self.x - self.flow*float(.046*swing)
        y0 = self.y if self.avatar.mesh else self.y - self.jaw*float(.032*expression.mouth)
        x, y = x0, y0
        # 전방을 향한 코·볼은 귀보다 많이 이동하고 먼 쪽은 작아진다.
        for _ in range(3):
            radius = (x/.61)**2 + ((y+.08)/.76)**2
            depth = .27*np.exp(-1.38*radius) + .045*np.exp(-((x/.14)**2+((y-.14)/.2)**2))
            distance = 1.+.14*(x*sy+y*sp)
            x = (x0*distance-sy*depth)/cy
            y = (y0*distance-sp*(cy*depth-sy*x))/cp
        mx, my = x*self.width+float(self.pivot[0]), y*self.width+float(self.pivot[1])
        if self.avatar.mesh:
            mx, my = self.avatar.mesh.inverse(mx, my, expression)
        rgb = self.avatar.render(expression, posed=False)
        if self.layers is not None:
            maps = self.layers.maps(mx, my, sy, sp, swing)
            color, alpha = self.layers.composite(rgb, self.avatar.rgb, self.alpha, maps)
            return cv2.cvtColor(color, cv2.COLOR_RGB2BGR), alpha
        mx = cv2.resize(mx, (self.size, self.size))
        my = cv2.resize(my, (self.size, self.size))
        color = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)
        alpha = cv2.remap(self.alpha, mx, my, cv2.INTER_LINEAR)
        return cv2.cvtColor(color, cv2.COLOR_RGB2BGR), alpha

    def preview(self, expression, dt):
        """아바타 단독 화면과 데모에도 같은 표면과 머리카락 움직임을 적용한다."""
        color, alpha = self.project(expression, dt)
        center = (self.size*.5, self.size*.5)
        matrix = cv2.getRotationMatrix2D(center, -float(expression.roll), .92)
        color = cv2.warpAffine(color, matrix, (self.size, self.size))
        alpha = cv2.warpAffine(alpha, matrix, (self.size, self.size))
        bg = np.full_like(color, (70, 52, 41))
        return cv2.blendLinear(bg, color, 1.-alpha, alpha)


def _clean_background(frame, plate, pivot, angle, width):
    """고정 카메라에서만 사용한다. 목과 어깨를 피해 머리 주변을 빈 배경으로 채운다."""
    x, y = pivot
    radius = width*1.37
    x0, y0 = max(0, int(x-radius)), max(0, int(y-radius))
    x1, y1 = min(frame.shape[1], int(x+radius)), min(frame.shape[0], int(y+radius))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.indices((y1-y0, x1-x0), dtype=np.float32)
    xx, yy = (xx+float(x0-x))/width, (yy+float(y0-y))/width
    u = math.cos(angle)*xx+math.sin(angle)*yy
    v = -math.sin(angle)*xx+math.cos(angle)*yy
    boundary = (u/.77)**2+((v+.21)/1.05)**2
    weight = np.clip((1.-boundary)*5., 0, 1)*np.clip((.64-v)*10., 0, 1)
    weight *= np.clip((abs(u)+.24-v)*9., 0, 1)
    roi = np.s_[y0:y1, x0:x1]
    frame[roi] = cv2.blendLinear(frame[roi], plate[roi], 1.-weight, weight)


def _neck_shadow(region, alpha, chin, width, tone):
    """턱 아래만 부드럽게 어둡게 하고 실제 피부에 가까운 픽셀에서만 색을 조정한다."""
    h, w = region.shape[:2]
    x0, y0 = max(0, int(chin[0]-width*.43)), max(0, int(chin[1]-width*.22))
    x1, y1 = min(w, int(chin[0]+width*.43)), min(h, int(chin[1]+width*.32))
    if x1 <= x0 or y1 <= y0:
        return
    neck = region[y0:y1, x0:x1]
    yy, xx = np.indices(neck.shape[:2], dtype=np.float32)
    dx = (xx+float(x0-chin[0]))/width
    dy = (yy+float(y0-chin[1]))/width
    falloff = np.exp(-((dx/.28)**2 + ((dy-.05)/.15)**2)*1.7)
    under = cv2.GaussianBlur(alpha[y0:y1, x0:x1], (0, 0), max(1., width*.046))
    shade = np.clip(under*2.3, 0., 1.)*falloff
    image = neck.astype(np.float32)
    if tone is not None:
        b,g,r = cv2.split(image)
        skin = np.clip((r-b-6)/24, 0, 1)*np.clip((r-g+6)/16, 0, 1)
        tint = (skin*falloff*.38)[..., None]
        image += (tone-image)*tint
    neck[:] = np.clip(image*(1-.26*shade[..., None]), 0, 255).astype(np.uint8)


class HeadComposite:
    def __init__(self, avatar, scale=1.06, smooth=.55, hair_motion=True):
        self.avatar = avatar
        self.scale, self.smooth = scale, smooth
        self.rig = HeadRig(avatar, hair_motion)
        self.background = None
        self.reset()

    def reset(self):
        self.last = None
        self.height_ratio = None
        self.travel = 0.
        self.rig.spring = HairMotion()

    def placement(self, points, dt, opened=0.):
        # 귀 사이의 축, 눈높이, 턱끝으로 위치와 단일 배율만 구한다.
        axis = points[72]-points[60]
        length = np.linalg.norm(axis)
        if length < 8:
            return None
        right = axis / length
        down = np.array([-right[1], right[0]])
        ears = (points[0]+points[32])*.5
        eyes = points[[60, 64, 68, 72]].mean(0)
        width = float((points[32]-points[0]) @ right)
        height = float((points[16]-eyes) @ down)
        if width < 12 or height < 6:
            return None
        # 발화 중 턱이 내려가도 머리 전체가 커지거나 아래로 움직이지 않게 한다.
        if self.height_ratio is None:
            self.height_ratio = height/width
        elif opened < .08:
            rate = 1-math.exp(-dt*4)
            self.height_ratio += rate*(height/width-self.height_ratio)
        height = width*self.height_ratio
        # 사람과 캐릭터의 턱 비율이 달라도 원본 머리를 가로·세로 동일 배율로 유지한다.
        span = self.rig.width
        drawing_height = max(.95*span, self.rig.chin[1]-self.rig.top)
        vertical = (min(height, width*.88)+.865*width)/drawing_height
        fit = np.clip(vertical, width/span, 1.36*width/span)
        scale = self.scale*fit
        offset = height-(self.rig.chin[1]-self.rig.pivot[1])*fit
        pivot = eyes + right*((ears-eyes) @ right)*.8 + down*offset*.9
        angle = math.atan2(right[1], right[0])
        state = np.array([*pivot, scale, angle])
        displacement = 0.
        if self.last is not None:
            delta = self.last-state
            delta[3] = (delta[3]+math.pi)%(2*math.pi)-math.pi
            speed = np.linalg.norm(delta[:2])/width
            # 머리 크기·기울기만 달라지는 동작도 빠르게 따라간다.
            change = max(speed, abs(delta[2])/max(scale, 1e-6), abs(delta[3])*.5)
            keep = placement_keep(self.smooth, dt, change, .12)
            state += keep*delta
            if speed < .4:
                displacement = (state[0]-self.last[0])/width
            else:
                self.rig.spring = HairMotion()
        self.last = state
        self.travel += float(displacement)
        return state

    def apply(self, frame, points, expression, dt=1/30):
        if points is None or np.shape(points) != (98, 2) or not np.isfinite(points).all():
            self.reset()
            return searching_frame(frame)
        state = self.placement(np.asarray(points, np.float64), dt, max(expression.mouth, expression.jaw))
        if state is None:
            self.reset()
            return searching_frame(frame)
        cx, cy, scale, angle = state
        pivot = tuple(map(float, self.rig.pivot))
        matrix = cv2.getRotationMatrix2D(pivot, -math.degrees(angle), float(scale))
        matrix[:, 2] += np.array([cx, cy])-pivot
        size = self.avatar.size
        corners = np.array([[0, 0], [0, size], [size, size], [size, 0]]) @ matrix[:, :2].T + matrix[:, 2]
        x0, y0 = np.maximum(0, np.floor(corners.min(0)).astype(int))
        x1, y1 = np.minimum(frame.shape[:2][::-1], np.ceil(corners.max(0)).astype(int))
        if x1 <= x0 or y1 <= y0:
            self.reset()
            return searching_frame(frame)
        matrix[:, 2] -= [x0, y0]
        color, mask = self.rig.project(expression, dt, self.travel)
        output_size = int(x1-x0), int(y1-y0)
        src = cv2.warpAffine(color, matrix, output_size)
        alpha = cv2.warpAffine(mask, matrix, output_size)
        if not alpha.any():
            self.reset()
            return searching_frame(frame)
        out = frame.copy()
        if self.background is not None and self.background.shape == out.shape:
            _clean_background(out, self.background, (cx, cy), angle, float(scale*self.rig.width/self.scale))
        patch = out[y0:y1, x0:x1]
        chin = matrix[:, :2] @ self.rig.chin + matrix[:, 2]
        _neck_shadow(patch, alpha, chin, float(scale*self.rig.width), self.rig.skin)
        patch[:] = cv2.blendLinear(patch, src, 1.-alpha, alpha)
        return out
