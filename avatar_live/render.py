"""캐릭터 마스크를 한 번 정렬하고 눈꺼풀·눈동자·입·치열을 독립적으로 합성한다."""
import math

import cv2
import numpy as np

from .blendshape import Lids, Lips, smooth
from .mesh import FaceMesh

if "." in __package__:
    from ..character_landmark import as58
    from ..character_landmark.detect_image import nose_enabled
    from ..character_segmentation.refine import dilated, refine_features
else:
    from character_landmark import as58
    from character_landmark.detect_image import nose_enabled
    from character_segmentation.refine import dilated, refine_features


def blend(dst, src, alpha):
    a = alpha[..., None].astype(np.float32)
    dst[:] = np.clip(dst*(1-a) + src*a, 0, 255).astype(np.uint8)


def rectangle(mask, margin=0):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return max(0, x-margin), max(0, y-margin), min(mask.shape[1], x+w+margin), min(mask.shape[0], y+h+margin)


def local_mask(shape, points, pad):
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
    return dilated(out, pad)


def ink_color(rgb, mask):
    colors = rgb[mask]
    if not len(colors):
        return (72, 46, 58)
    order = np.argsort(colors.astype(np.float32) @ [.299, .587, .114])
    c = np.median(colors[order[:max(1, len(order)//8)]], axis=0)
    return tuple(map(int, c)) if c.mean() < 150 else (72, 46, 58)


class Eye:
    def __init__(self, rgb, mask, iris, points, iris_points=None):
        x, y, r, b = rectangle(mask, 3)
        self.box = np.s_[y:b, x:r]
        self.texture = rgb[self.box].copy()
        self.mask = mask[self.box]
        self.ink = ink_color(rgb, mask)
        self.yy, self.xx = np.indices(self.mask.shape, dtype=np.float32)
        self.w = max(4, float(np.ptp(points[:, 0])))
        self.h = max(2, float(np.ptp(points[:, 1])))
        self.cx, self.cy = points.mean(0) - [x, y]
        self.cx, self.cy = float(self.cx), float(self.cy)
        self.move = np.zeros_like(self.yy)
        if iris[self.box].sum() > self.w**2*.02:
            inside = cv2.distanceTransform(self.mask.astype(np.uint8), cv2.DIST_L2, 3)
            self.move = np.clip(inside/(.22*self.w), 0, 1)
        u = (self.xx-self.cx)/(.54*self.w)
        self.closed = self.cy + self.h*(.21-.18*u*u)
        self.lids = Lids(self, points, iris_points, [x, y]) if iris_points is not None else None

    def draw(self, frame, blink, gaze_x, gaze_y, squint=0., cheek=0., adjustment=None):
        dst = frame[self.box]
        if self.lids is not None:
            self.lids.draw(dst, self, blink, (gaze_x, gaze_y), squint, cheek, adjustment)
            return
        texture = self.texture
        if abs(gaze_x)+abs(gaze_y) > .01:
            texture = cv2.remap(texture, self.xx-self.move*float(gaze_x*self.w*.13),
                                self.yy-self.move*float(gaze_y*self.h*.12), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        if blink < .025:
            dst[self.mask] = texture[self.mask]
            return
        # 눈동자는 납작하게 만들지 않고 위아래 눈꺼풀 사이에서 가린다.
        upper = self.closed - (1-blink)*self.h*.88
        lower = self.closed + (1-blink)*self.h*.53
        visible = self.mask & (self.yy >= upper) & (self.yy <= lower)
        if blink < .96:
            dst[visible] = texture[visible]
        xs = np.where(np.abs(self.xx[0]-self.cx) <= .54*self.w)[0]
        if len(xs) > 1:
            curve = np.column_stack([xs, np.rint(upper[0, xs])]).astype(np.int32)
            stroke = np.zeros(self.mask.shape, np.uint8)
            cv2.polylines(stroke, [curve], False, 255, max(1, round(.058*self.w)), cv2.LINE_AA)
            if blink < .8:
                stroke[~self.mask] = 0
            blend(dst, np.array(self.ink, np.float32), stroke.astype(np.float32)/255)


def tooth_exposure(e, lower):
    """무표정 대비 입술 간격과 윗입술·아랫입술의 독립적인 움직임으로 노출 깊이를 정한다."""
    opened = float(np.clip(e.mouth, 0., 1.))
    if opened <= .10:
        return 0.
    levels = (.10, .20, .40, .60, .80, 1.)
    values = (0., 0., .10, .25, .45, .65) if lower else (0., .15, .40, .65, .85, 1.)
    exposure = np.interp(opened, levels, values)
    smile = max(0., sum(e.corners)*.5)
    motion = .23*e.lower_lip if lower else .25*e.upper_lip+.15*smile
    exposure += motion*float(smooth((opened-.10)/.20))
    return float(np.clip(exposure*(1-.52*e.pucker), 0., 1.))


class Teeth:
    """분리된 실제 치열의 끝 모양과 색을 유지하고 잇몸 쪽을 입 곡선에 고정한다."""
    def __init__(self, pixels, lower, mouth_edges=None, span=None):
        x, y, r, b = rectangle(pixels[..., 3] > 0)
        self.left, self.right = -.94, .94
        if mouth_edges is not None:
            # 한쪽에만 덧니가 있는 경우 원래 입 너비 대비 위치와 크기를 보존한다.
            start, end = mouth_edges
            self.left = 2*(x-start)/(end-start)-1
            self.right = 2*(r-start)/(end-start)-1
        elif span is not None:
            self.left, self.right = 2*float(span[0])-1, 2*float(span[1])-1
        rgba = pixels[y:b, x:r]
        self.lower = lower
        if lower:
            rgba = rgba[::-1]
        active = rgba[..., 3] > 0
        self.edge = active.argmax(0).astype(np.float32)
        self.depth = float((len(active)-active[::-1].argmax(0)-self.edge).max())
        self.texture = np.ascontiguousarray(rgba, dtype=np.float32)
        self.texture[..., 3] /= 255.
        self.texture[..., :3] *= self.texture[..., 3:]

    def draw(self, dst, x, y, top, bottom, inside, width, rest_width, e):
        visible = tooth_exposure(e, self.lower)
        if visible <= 0:
            return
        w = self.texture.shape[1]
        span = self.right-self.left
        if span <= 0:
            return
        # 치아 크기와 가로 간격은 캐릭터의 기준 폭에 고정한다. 좁아진 입술은 바깥쪽 이를 가린다.
        u = x*(width/rest_width)
        mx = ((u-self.left)/span * max(w-1, 1)).astype(np.float32)
        edge = np.interp(mx[0], np.arange(w), self.edge).astype(np.float32)
        depth = (bottom-y) if self.lower else (y-top)
        scale = rest_width*.5*span/w
        # 치아를 축소하지 않고 입술 뒤로 숨긴다. 긴 덧니 끝이 먼저 드러난다.
        # 입술 선 중심에서 안쪽 경계까지의 거리를 빼 가는 치아도 선에 묻히지 않게 한다.
        inset = np.minimum(.018*width, .20*(bottom-top))
        my = (edge + (1-visible)*self.depth + np.maximum(0, depth-inset)/max(.001, scale)).astype(np.float32)
        rgba = cv2.remap(self.texture, mx, my, cv2.INTER_LINEAR)
        limit = (bottom-top)*(.44 if self.lower else .55)
        region = inside & (u >= self.left) & (u <= self.right)
        cover = (region*np.clip(limit-depth, 0., 1.)*float(smooth(visible/.08)))[..., None]
        dst[:] = np.clip(dst*(1-rgba[..., 3:]*cover)+rgba[..., :3]*cover, 0, 255)


class Mouth:
    def __init__(self, rgb, mask, labels, extras, points, fallback=None):
        x, y, r, b = rectangle(mask)
        self.width = max(float(r-x), np.ptp(points[:, 0]), 5.)
        self.cx, self.cy = (x+r)/2, (y+b)/2
        self.ink = ink_color(rgb, mask)
        self.rest = rgb[y:b, x:r].copy()
        self.rest_mask = mask[y:b, x:r]
        self.rect = np.s_[y:b, x:r]
        self.drawn_closed = (b-y) < self.width*.23 and not (labels > 1).any()
        self.teeth = []
        for idx, name in ((4, "upper_teeth"), (5, "lower_teeth")):
            seen = labels == idx
            entry = (fallback or {}).get(name, {})
            replace = entry.get("source") == "auto" and name in extras
            original = seen.any() and not replace
            if original:
                pixels = np.dstack((rgb, seen.astype(np.uint8)*255))
            else:
                pixels = extras.get(name)
            if pixels is not None and pixels[..., 3].any():
                self.teeth.append(Teeth(pixels, idx == 5, (x, r) if original else None, entry.get("span")))
        self.cavity = self.color(rgb, labels == 2, (97, 40, 58))
        self.tongue = self.color(rgb, labels == 3, (232, 113, 127))
        self.rest_curve = self.curvature(mask[y:b, x:r])
        self.lips = Lips(points) if len(points) == 20 else None

    @staticmethod
    def color(rgb, mask, default):
        if mask.sum() < 4:
            return default
        return tuple(map(int, np.median(rgb[mask], axis=0)))

    @staticmethod
    def curvature(mask):
        mid = mask.shape[1]//2
        y, x = np.nonzero(mask)
        center = y[abs(x-mid) <= .22*mid]
        corners = y[abs(x-mid) >= .82*mid]
        if not len(center) or not len(corners):
            return 0.
        return float(np.clip((center.mean()-corners.mean())/mask.shape[1], -.14, .14))

    def draw(self, frame, e, adjustment=None):
        amount, smile = e.mouth, e.smile
        if self.lips:
            width, height = self.lips.dimensions(e, self.width)
        else:
            width = float(self.width*(1+.19*smile-.08*amount))
            height = float(self.width*.58*amount)
        cx, cy = self.cx, self.cy+.17*height
        if self.lips:
            cx += float(.05*e.jaw_shift*self.width)
        extent = max(width, float(self.width))
        x0, y0 = max(0, int(cx-extent*.7)), max(0, int(cy-extent*.8))
        dst = frame[y0:int(cy+extent*.8+1), x0:int(cx+extent*.7+1)]
        if not dst.size:
            return
        strength = max(amount, abs(smile)*.65)
        if self.lips:
            strength = max(strength, e.stretch, e.pucker, .65*max(map(abs, e.corners)),
                           .45*abs(e.jaw_shift))
        mix = float(smooth(strength/.14)) if self.drawn_closed else 1.
        if mix < 1:
            skin = dst.copy()
            frame[self.rect][self.rest_mask] = self.rest[self.rest_mask]
            if mix == 0:
                return
            original = dst.copy()
            dst[:] = skin
        yy, xx = np.indices(dst.shape[:2], dtype=np.float32)
        u = (xx+x0-cx)*2/width
        v = yy+y0-cy
        if self.lips:
            center, top, bottom = self.lips.curves(u, e, width, height, self.rest_curve)
            if adjustment is not None:
                upper, lower = adjustment.curves(u, top, bottom, width)
                center += .5*((upper-top)+(lower-bottom))
                top, bottom = upper, lower
        else:
            arc = np.maximum(0, 1-u*u)**.66
            center = (self.rest_curve+.16*smile)*width*(.34-u*u)
            top, bottom = center-.42*height*arc, center+.58*height*arc
        inside = (abs(u) < 1) & (v >= top) & (v <= bottom)
        if height > 1:
            dst[inside] = self.cavity
            dst[inside & (v > center+height*(.12+.45*u*u))] = self.tongue
            for teeth in self.teeth:
                teeth.draw(dst, u, v, top, bottom, inside, width, self.width, e)
        xs = np.where(abs(u[0]) <= 1)[0]
        if len(xs):
            path = np.column_stack([np.r_[xs, xs[::-1]],
                                    np.r_[top[0, xs], bottom[0, xs[::-1]]]+cy-y0])
            learned = adjustment is not None and adjustment.ink is not None
            strokes = np.zeros(dst.shape[:2], np.uint8) if learned else dst
            cv2.polylines(strokes, [(path*16).round().astype(np.int32)], True, 255 if learned else self.ink,
                          max(1, round(width*.036)), cv2.LINE_AA, shift=4)
            if learned:
                opacity = adjustment.blend_ink(strokes.astype(np.float32)/255, u, v/width)
                blend(dst, np.asarray(self.ink, np.float32), opacity)
        if mix < 1:
            cv2.addWeighted(dst, mix, original, 1-mix, 0, dst)


def align(data, size, refine=True):
    full = np.array(data.face["landmarks"], dtype=np.float32)
    points = as58(full)
    x1, y1, x2, y2 = data.face["box"]
    side = max(x2-x1, y2-y1)
    if side <= 0:
        raise ValueError("캐릭터 얼굴 범위를 확인하세요.")
    center = ((x1+x2)/2, (y1+y2)/2-.115*side)
    axis = points[35:43].mean(0)-points[27:35].mean(0)
    angle = math.degrees(math.atan2(axis[1], axis[0]))
    extent = side*1.58
    if "head" in data.regions:
        origin, mask = data.regions["head"]
        contour = cv2.findNonZero(mask)
        if contour is None:
            raise ValueError("머리 마스크가 비어 있습니다. 분할을 수정하거나 --face-only를 사용하세요.")
        # 머리 전체가 회전하더라도 캔버스 안에 들어가게 한다.
        basis = cv2.getRotationMatrix2D((0, 0), angle, 1.)[:, :2]
        bounds = cv2.convexHull(contour).reshape(-1, 2) @ basis.T
        center = tuple(map(float, (bounds.min(0)+bounds.max(0))*.5 @ basis + origin))
        extent = max(float(np.ptp(bounds, axis=0).max())*1.12, 1.)
    matrix = cv2.getRotationMatrix2D(center, angle, size/extent)
    matrix[:, 2] += size/2 - np.array(center)
    rgb = cv2.warpAffine(data.rgb, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
    # 웹캠 합성에서는 원본 이미지 밖과 투명 PNG의 빈 부분을 제외한다.
    labels = {"alpha": cv2.warpAffine(data.original[..., 3], matrix, (size, size))}
    for task, (origin, mask) in data.regions.items():
        if (task == "face" and refine and "corrected_from" not in data.info
                and min(np.ptp(points[i:i+8, 0]) for i in (27, 35)) >= 48):
            # 고해상도 아바타에 한해 원본의 속눈썹 등을 포함한다. 저장한 분할은 유지한다.
            x, y = origin
            mask = mask.copy()
            refine_features(data.rgb[y:y+mask.shape[0], x:x+mask.shape[1]], mask, points-origin)
        local = matrix.copy()
        local[:, 2] += matrix[:, :2] @ origin
        labels[task] = cv2.warpAffine(mask, local, (size, size), flags=cv2.INTER_NEAREST)
    return rgb, labels, full @ matrix[:, :2].T + matrix[:, 2]


class Avatar:
    def __init__(self, data, size=512, nose="auto", refine=True, mesh=True,
                 blendshapes=True, depth_layers=True):
        rgb, labels, self.landmarks = align(data, size, refine)
        p = as58(self.landmarks)
        self.points = p
        self.alpha = labels["alpha"]
        self.head = labels.get("head")
        self.blendshapes = blendshapes and len(self.landmarks) == 98
        self.expression_model = None
        self.depth_layers = depth_layers and self.head is not None
        self.size = size
        self.rgb = rgb
        self.nose = nose
        self.nose_point = p[45]
        self.eyes, self.brows, self.warnings = [], [], []
        self.mesh = None
        if mesh and len(self.landmarks) == 98:
            try:
                self.mesh = FaceMesh(self.landmarks, size)
            except (ValueError, cv2.error) as exc:
                self.warnings.append(f"메시를 만들 수 없어 부위별 합성만 사용합니다. {exc}")
        face = labels["face"]
        mouth = labels.get("mouth", np.zeros_like(face))
        removed = np.zeros_like(face, bool)
        self.span = float(np.linalg.norm(p[0]-p[16]))
        eye_sides = np.zeros_like(removed)
        under_eyes = np.zeros_like(removed)
        for side, (eye, brow) in enumerate(((27, 17), (35, 22))):
            if self.blendshapes:
                q = self.landmarks[39+12*side:51+12*side]
                iris_points = self.landmarks[63+5*side:68+5*side]
                brow_points = self.landmarks[25+7*side:32+7*side]
            else:
                q, iris_points, brow_points = p[eye:eye+8], None, p[brow:brow+5]
            width = float(np.ptp(q[:, 0]))
            support = local_mask(face.shape, q, width*.30)
            mask = np.isin(face, (3, 4)) & support
            if mask.sum() > max(6, width*width*.04):
                component = np.zeros_like(face)
                curves, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(component, curves, -1, 1, cv2.FILLED)
                mask = dilated(component, width*.025) & support
                yy, xx = np.nonzero(mask)
                below = yy > q[:, 1].max()
                outside = abs(xx-q[:, 0].mean()) > .69*width
                eye_sides[yy[outside], xx[outside]] = True
                under_eyes[yy[below], xx[below]] = True
                removed |= mask
                self.eyes.append(Eye(rgb, mask, face == 4, q, iris_points))
            else:
                self.warnings.append(f"눈 {eye} 분할 부족. 해당 눈을 고정합니다.")
                self.eyes.append(None)
            brow_mask = (face == 2) & local_mask(face.shape, brow_points, width*.18) & ~removed
            if brow_mask.sum() >= 4:
                _, ids, stats, _ = cv2.connectedComponentsWithStats(brow_mask.astype(np.uint8))
                brow_mask &= stats[ids, cv2.CC_STAT_AREA] >= max(2, .06*brow_mask.sum())
            if brow_mask.sum() >= 4:
                brow_mask = dilated(brow_mask, width*.014) & ~removed
                yy, xx = np.nonzero(brow_mask)
                self.brows.append((yy, xx, rgb[yy, xx].copy()))
                removed |= brow_mask
            else:
                self.warnings.append(f"눈썹 {brow} 분할 부족. 해당 눈썹을 고정합니다.")
                self.brows.append(None)
        q = self.landmarks[78:98] if self.blendshapes else p[46:]
        support = local_mask(face.shape, q, np.ptp(q[:, 0])*.18)
        mouth[~support] = 0
        active = mouth > 0
        if active.sum() < 4:
            active = (face == 5) & support
        self.mouth = None
        if active.any():
            active = dilated(active, max(1, self.span*.009))
            self.mouth = Mouth(rgb, active, mouth, data.extras, q, data.face.get("fallback"))
            removed |= active
        else:
            self.warnings.append("입이 분리되지 않아 입을 고정합니다.")
        # 원본에서 코로 사용할 수 있는 작은 획만 숨긴다. 회전하면 같은 획을 복원한다.
        self.yy, self.xx = np.indices(face.shape, dtype=np.float32)
        nx, ny = self.nose_point
        roi = ((self.xx-nx)**2+(self.yy-ny)**2 < (.055*self.span)**2) & ~removed & (face == 1)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mark = roi & (gray < (float(np.median(gray[roi]))-44 if roi.any() else 0))
        self.mark = dilated(mark, 1) & roi if 1 <= mark.sum() < roi.sum()*.26 else np.zeros_like(roi)
        removed |= self.mark
        self.base = cv2.inpaint(rgb, removed.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        # 단색 그림에서는 인페인팅 시 속눈썹과 홍조가 피부로 번지는 것을 막는다.
        skin = rgb[(face == 1) & ~removed]
        if len(skin) > 50:
            tone = np.median(skin, axis=0)
            if np.median(np.linalg.norm(skin-tone, axis=1)) < 9:
                self.base[removed] = tone
                # 마스크 가장자리에 붙은 볼터치나 머리카락을 통째로 지우지 않는다.
                blush = (rgb[..., 0] > tone[0]-18) & (rgb[..., 1] > tone[1]-66) & (rgb[..., 2] < tone[2]+8)
                # 눈 가장자리와 맞닿은 넓은 머리카락을 연결 성분 크기로 구분한다.
                dark = gray < float(np.mean(tone))*.58
                _, ids, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
                hair = dark & (stats[ids, cv2.CC_STAT_AREA] > self.span**2*.105)
                restore = (under_eyes & blush) | (eye_sides & hair)
                self.base[restore] = rgb[restore]
        # 눈·코·턱 쪽의 깊이를 다르게 두고 바깥쪽 배경은 고정한다.
        self.cx, self.cy = map(float, p[27:43].mean(0))
        dx = (self.xx-self.cx)/size
        dy = (self.yy-self.cy)/size
        radius = (dx/.47)**2+(dy/.47)**2
        self.falloff = np.clip((1-radius)*1.55, 0, 1)
        self.falloff = self.falloff**2*(3-2*self.falloff)
        self.depth = self.falloff*(.08+.135*np.exp(-((dx/.24)**2+(dy/.25)**2)))
        self.jaw = np.exp(-((self.xx-float(p[8,0]))/(size*.19))**2
                          -((self.yy-float(p[8,1]))/(size*.072))**2)

    def render(self, e, *, posed=True):
        frame = self.base.copy()
        changes = self.expression_model.predict(self, e) if self.expression_model else (None,)*3
        for eye, adjustment, blink, squint, cheek in zip(self.eyes, changes[:2], (e.blink_l, e.blink_r),
                                            (e.squint_l, e.squint_r), (e.cheek_l, e.cheek_r)):
            if eye is not None:
                eye.draw(frame, blink, e.gaze_x, e.gaze_y, squint, cheek, adjustment)
        for brow, raised in zip(self.brows, (e.brow_l, e.brow_r)):
            if brow is not None:
                y, x, colors = brow
                y = y - round(float(raised)*(.032 if self.mesh else .045)*self.span)
                valid = (y >= 0) & (y < self.size)
                frame[y[valid], x[valid]] = colors[valid]
        if self.mouth:
            self.mouth.draw(frame, e, changes[2])
        if nose_enabled(e.yaw, e.pitch, self.nose):
            start = .005 if self.blendshapes else .03
            angle = max(abs(e.yaw), abs(e.pitch))
            alpha = 1. if self.nose == "show" else float(start+(1-start)*smooth((angle-10)/5))
            if self.mark.any():
                frame[self.mark] = np.rint((1-alpha)*frame[self.mark]+alpha*self.rgb[self.mark])
            else:
                direction = float(np.clip(e.yaw/10., -1., 1.))
                shape = np.array([[0, -1], [.64*direction, .25], [-.4*direction, .64]])
                pts = self.nose_point + self.span*.025*shape
                if self.blendshapes:
                    tip, bridge, l, r, bottom = self.landmarks[73:78]
                    pts[0] += .1*(bridge-tip)
                    pts[1] += .06*direction*(r-l)
                    pts[2] += .12*(bottom-tip)
                x, y = np.maximum(0, pts.min(0).astype(int)-5)
                right, lower = pts.max(0).astype(int)+6
                roi = frame[y:lower, x:right]
                if roi.size:
                    stroke = roi.copy()
                    cv2.polylines(stroke, [(pts-[x,y]).round().astype(np.int32)], False, (134, 83, 79),
                                  max(1, round(self.span*.007)), cv2.LINE_AA)
                    cv2.addWeighted(stroke, alpha, roi, 1-alpha, 0, roi)
        # 웹캠 합성은 사람의 실제 눈 기울기와 턱 좌표로 회전·이동을 한 번만 적용한다.
        if not posed or (not self.mesh and max(abs(e.yaw), abs(e.pitch), abs(e.roll)) < .05
                         and (not self.mouth or e.mouth < .025)):
            return frame
        yaw, pitch, roll = map(math.radians, (e.yaw, e.pitch, e.roll))
        dx, dy = self.xx-self.cx, self.yy-self.cy
        x = self.xx + self.falloff*((math.cos(roll)/math.cos(.75*yaw)-1)*dx + math.sin(roll)*dy)
        y = self.yy + self.falloff*((math.cos(roll)/math.cos(.75*pitch)-1)*dy - math.sin(roll)*dx)
        x -= math.sin(yaw)*self.size*self.depth
        y -= math.sin(pitch)*self.size*self.depth
        if self.mesh:
            x, y = self.mesh.inverse(x, y, e)
        elif self.mouth:
            y -= self.jaw*float(e.mouth*.035*self.span)
        return cv2.remap(frame, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
