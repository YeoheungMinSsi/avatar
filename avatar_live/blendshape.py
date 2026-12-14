"""캐릭터의 기준 윤곽을 저장하고 표정별 모양을 연속적으로 섞는다."""
import cv2
import numpy as np

if "." in __package__:
    from ..character_expression.geometry import blend_lid
else:
    from character_expression.geometry import blend_lid


def smooth(value):
    t = np.clip(value, 0, 1)
    return t*t*(3-2*t)


def curve(xs, points):
    """원화의 획을 따라 보간한다. 겹치거나 역순인 점에서도 유한한 값을 반환한다."""
    q = points[np.argsort(points[:, 0])]
    return np.interp(xs, q[:, 0], q[:, 1]).astype(np.float32)


class Lids:
    def __init__(self, eye, contour, iris, origin):
        q = contour-origin
        center, north, east, south, west = iris-origin
        xs = eye.xx[0]
        # 위 5점과 아래 5점이 양 끝 2점을 공유한다.
        top = curve(xs, q[[11, 0, 1, 2, 3, 4, 5]])
        bottom = curve(xs, q[5:12])
        mid = (q[11, 0]+q[5, 0])*.5
        u = (xs-float(mid))/(.53*eye.w)
        self.arch = np.maximum(0., 1-u*u)
        # 눌린 안쪽 점으로 폐안 선이 꺾이지 않게 눈꼬리 기울기와 곡률을 분리한다.
        edge = curve(xs, q[[11, 5]])
        rest = .44*top+.56*bottom
        closed = .78*edge+.22*rest+.16*eye.h*self.arch
        self.closed = cv2.GaussianBlur(closed[None], (0, 1), max(1., .08*eye.w))[0]
        # 윤곽점에서 벗어난 속눈썹도 원본 마스크의 위쪽 경계에 포함한다.
        roof = np.argmax(eye.mask, axis=0)
        floor = len(eye.mask)-1-np.argmax(eye.mask[::-1], axis=0)
        valid = np.flatnonzero(eye.mask.any(0))
        roof = np.interp(xs, valid, roof[valid])
        floor = np.interp(xs, valid, floor[valid])
        self.top = np.minimum(top, roof).astype(np.float32)-1
        self.bottom = np.maximum(bottom, floor).astype(np.float32)+1
        self.outer = smooth((1.08-np.abs(u))/.13)
        # 홍채 안의 하이라이트는 같은 양만큼 옮기고 눈 가장자리는 고정한다.
        rx = float(np.clip((east[0]-west[0])*.5, eye.w*.12, eye.w*.43))
        ry = float(np.clip((south[1]-north[1])*.5, eye.h*.16, eye.h*.47))
        radius = ((eye.xx-float(center[0]))/rx)**2+((eye.yy-float(center[1]))/ry)**2
        self.shift = np.minimum(eye.move*1.3, 1.)*smooth((4.-radius)/2.6)
        self.dx = min(.115*eye.w, .38*(eye.w-2*rx))
        self.dy = min(.12*eye.h, .42*(eye.h-2*ry))

    def draw(self, dst, eye, blink, gaze, squint, cheek, adjustment=None):
        close = float(smooth(blink))
        # 위·아래 눈꺼풀이 홍채를 가린다. 홍채 자체는 압축하지 않는다.
        top, bottom = blend_lid(self.top, self.bottom, self.closed, self.arch, eye.h,
                                blink, cheek, squint)
        if adjustment is not None:
            u = (eye.xx-eye.cx)*2/eye.w
            top, bottom = adjustment.curves(u[0], top, bottom, eye.w)
        gx, gy = gaze
        pixels = eye.texture
        if gx or gy:
            pixels = cv2.remap(pixels, eye.xx-self.shift*float(gx*self.dx),
                               eye.yy-self.shift*float(gy*self.dy), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        visible = np.clip(np.minimum(eye.yy-top, bottom-eye.yy)+.5, 0, 1)
        visible *= eye.mask * float(smooth((1-close)*10))
        # 날개 부분은 눈이 닫히는 동안 축소하고 감긴 선의 양 끝은 가늘게 만든다.
        visible *= 1-close*(1-self.outer)
        weight = float(smooth(close*5))
        thickness = max(1., eye.w*.035)*(.54+.46*self.arch)
        lash = np.clip(thickness+.5-np.abs(eye.yy-top), 0, 1)
        if adjustment is not None and weight:
            lash = adjustment.blend_ink(lash, u, (eye.yy-eye.cy)/eye.w)
        lash = lash*self.outer*weight
        base = dst+(pixels.astype(np.float32)-dst)*visible[..., None]
        dst[:] = np.rint(np.clip(base+(np.asarray(eye.ink, np.float32)-base)*lash[..., None], 0, 255))


class Lips:
    """바깥 12점과 안쪽 8점에서 입꼬리 기울기와 입술 두께의 기준 곡선을 만든다."""
    def __init__(self, points):
        outer, inner = points[:12], points[12:]
        self.axis = np.linspace(-1., 1., 65, dtype=np.float32)
        def profile(loop):
            n = len(loop)//2
            span = max(1., loop[n, 0]-loop[0, 0])
            xs = loop[0, 0] + (self.axis+1)*span*.5
            top = curve(xs, loop[:n+1])
            bottom = curve(xs, loop[[0, *range(n, 2*n)]])
            return ((top+bottom)*.5 - loop[:, 1].mean())/span, np.maximum(bottom-top, 0)/span
        middle, gap = profile(outer)
        inside, hole = profile(inner)
        # 다문 입의 불확실한 안쪽 점은 열림 형태를 결정하지 않는다.
        quality = float(smooth((hole[32]-.055)/.16))
        self.middle = np.clip(middle*.7+inside*.3, -.15, .15)
        shape = .35*gap+.65*hole
        self.gap = np.clip(shape/max(.06, float(shape[32])), .1, 1.15)
        self.quality = quality

    def dimensions(self, e, width):
        w = width*(1+.20*e.stretch-.35*e.pucker+.09*e.smile-.04*e.mouth)
        h = width*e.mouth*(.56-.16*e.stretch+.12*e.pucker)
        return float(w), float(h)

    def curves(self, u, e, w, h, rest_curve):
        # 다문 입·넓은 입·둥근 입·크게 벌린 입 사이를 섞는다.
        a = np.clip(1-u*u, 0, 1)
        opened = a**.66
        rounded = a**.47
        wide = a**.90
        arc = opened+(rounded-opened)*e.pucker+(wide-opened)*e.stretch
        native = np.interp(u, self.axis, self.gap).astype(np.float32)
        arc += .35*self.quality*(native-arc)*np.minimum(1., a*5)
        mid = np.interp(u, self.axis, self.middle).astype(np.float32)
        mid = .47*mid + .53*rest_curve*(.34-u*u)
        left, right = e.corners
        corners = left*np.minimum(u, 0)**2+right*np.maximum(u, 0)**2
        center = w*(mid*(1-.75*e.pucker)-.106*corners+.023*e.smile)
        upper = np.clip(.39+.105*(e.upper_lip-e.lower_lip), .27, .55)
        return center, center-upper*h*arc, center+(1-upper)*h*arc
