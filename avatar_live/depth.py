"""정렬된 원화에서 가림 순서를 만들고 깊이가 다른 표면을 뒤에서 앞으로 합성한다."""
import cv2
import numpy as np

from .blendshape import smooth


def _extend(rgb, source, target):
    """회전으로 새로 드러나는 좁은 띠만 가장 가까운 같은 부위 색으로 채운다."""
    if not source.any() or not target.any():
        return
    _, indices = cv2.distanceTransformWithLabels(
        (~source).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((int(indices.max())+1, 3), np.uint8)
    lookup[indices[source]] = rgb[source]
    rgb[target] = lookup[indices[target]]


def _soft(mask, width):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(.6, width*.002))


class DepthLayers:
    """머리 분할의 피부·머리카락·귀 후보를 기준으로 앞머리 경계를 보완한다."""
    def __init__(self, avatar, pivot, x, y):
        self.size = avatar.size
        self.width = w = avatar.span
        head = avatar.head
        u = (avatar.xx-float(pivot[0]))/w
        v = (avatar.yy-float(pivot[1]))/w
        eyes = (avatar.cy-float(pivot[1]))/w
        hair = head == 2
        skin = head == 1
        ears = head == 3
        # 이마·관자놀이를 덮는 머리카락은 눈보다 앞에 둔다. 아래쪽 옆머리는 뒤로 보낸다.
        limit = eyes+.07+.11*smooth((np.abs(u)-.25)/.22)
        fringe = (v < limit) & (np.abs(u) < .55)
        k = max(1, round(w*.016))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
        def inside(mask):
            return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        core, locks = inside(skin), inside(hair)
        # 저해상도 마스크가 원화보다 거칠면 피부색에 가까운 경계만 수정한다.
        if core.any() and locks.any():
            rgb = avatar.rgb.astype(np.float32)
            tone = np.median(rgb[core], axis=0)
            tint = np.median(rgb[locks], axis=0)
            gap = np.linalg.norm(tone-tint)
            if gap > 38:
                edge = fringe & (skin | hair) & ~core & ~locks
                edge &= cv2.dilate(skin.astype(np.uint8), kernel).astype(bool)
                edge &= cv2.dilate(hair.astype(np.uint8), kernel).astype(bool)
                colors = rgb[edge]
                skin[edge] = np.linalg.norm(colors-tone, axis=1) < np.linalg.norm(colors-tint, axis=1)
                hair[edge] = ~skin[edge]
        self.front = hair & fringe
        self.back = hair & ~fringe
        self.ears = ears
        self.face = skin
        # 원본에 없던 그림을 복제하지 않도록 이마 바로 위의 짧은 구간만 연장한다.
        distance = cv2.distanceTransform((~skin).astype(np.uint8), cv2.DIST_L2, 3)
        weight = smooth((limit-v)/.09)*smooth((.54-np.abs(u))/.08)*smooth((v+.77)/.17)
        self.hidden = self.front & (distance < .084*w) & (weight > .999)
        fill = avatar.base.copy()
        _extend(fill, core, self.hidden)
        self.fill = fill[self.hidden]
        # 뒤쪽 머리와 귀를 한 텍스처에 두고 귀 위치의 역투영량만 다르게 한다.
        self.rear = avatar.rgb.copy()
        _extend(self.rear, hair | ears, skin & ~inside(core))
        self.face_alpha = _soft(skin | self.hidden, w)
        self.front_alpha = hair.astype(np.float32)*weight
        self.ear_depth = cv2.GaussianBlur(cv2.resize(ears.astype(np.float32), x.shape[::-1]),
                                          (0, 0), max(1., x.shape[0]*.03))
        # 눈꼬리와 코 위치로부터 캐릭터마다 다르게 변하는 깊이 가중치.
        self.cheek = np.exp(-((x/.45)**2+((y-eyes)/.41)**2))*smooth((.44-np.abs(x))/.16)
        self.fringe = np.exp(-((x/.48)**2+((y-eyes+.20)/.38)**2))*smooth((.44-np.abs(x))/.18)
        self.edge = smooth((np.abs(x)-.35)/.16)*smooth((.27-np.abs(y))/.12)
        self.eye_weight = []
        for start in (27, 35):
            q = (avatar.points[start:start+8]-pivot)/w
            cx, cy = map(float, q.mean(0))
            rx = float(np.clip(np.ptp(q[:, 0])*.85, .10, .28))
            ry = float(np.clip(np.ptp(q[:, 1])*1.2, .10, .31))
            self.eye_weight.append((x-cx, np.exp(-((x-cx)/rx)**2-((y-cy)/ry)**2)))

    def maps(self, mx, my, sy, sp, swing):
        """모든 오프셋을 정면에서 0으로 둔다. 회전 방향의 먼 눈은 가시 폭을 줄인다."""
        w = self.width
        fx = mx-w*.038*sy*self.cheek
        fy = my-w*.024*sp*self.cheek
        for sign, (dx, weight) in zip((-1, 1), self.eye_weight):
            # 양수 yaw에서는 화면 오른쪽 눈이 먼 쪽이다.
            fx += w*dx*weight*(.26*max(0., sign*sy)-.065*max(0., -sign*sy))
        rear = .034*self.edge+.021*self.ear_depth
        bx, by = mx+w*sy*rear, my+w*.56*sp*rear
        hx = mx-w*(.072*sy+.012*swing)*self.fringe
        hy = my-w*.060*sp*self.fringe
        return (bx, by), (fx, fy), (hx, hy)

    def composite(self, rgb, original, alpha, maps):
        size = (self.size, self.size)
        def resample(src, coords):
            return cv2.remap(src, coords[0], coords[1], cv2.INTER_LINEAR)
        rear, face, front = [(cv2.resize(x, size), cv2.resize(y, size)) for x, y in maps]
        # 머리카락 아래에서 드러날 피부색을 미리 채우고 원본 앞머리를 마지막에 덮는다.
        rgb[self.hidden] = self.fill
        result = resample(self.rear, rear)
        cover = resample(self.face_alpha, face)
        result = cv2.blendLinear(result, resample(rgb, face), 1-cover, cover)
        bangs = resample(self.front_alpha, front)
        result = cv2.blendLinear(result, resample(original, front), 1-bangs, bangs)
        # 투명 PNG의 실제 알파를 사용하고 내부 레이어 간의 틈은 뒤쪽 색으로 채운다.
        mask = resample(alpha, rear)
        return result, mask
