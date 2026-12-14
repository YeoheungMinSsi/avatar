"""캐릭터 98점의 삼각형 연결을 고정하고 표정에 따른 국소 변위를 보간한다."""
import json

import cv2
import numpy as np
from PIL import Image


def signed_area(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b-a, c-a
    return u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]


def triangulate(vertices, size):
    """입을 다물 때 겹치는 점과 화면을 벗어난 점은 연결에서만 제외한다."""
    subdiv = cv2.Subdiv2D((0, 0, size, size))
    ids = {}
    # 외곽 고정점부터 삽입해 화면 네 모서리를 보존한다.
    for i in [*range(98, len(vertices)), *range(98)]:
        point = vertices[i]
        if (point < 0).any() or (point >= size).any():
            continue
        if ids and np.min(np.sum((vertices[list(ids.values())]-point)**2, axis=1)) < .25:
            continue
        key = tuple(map(float, point))
        subdiv.insert(key)
        ids[key] = i
    faces = []
    for tri in subdiv.getTriangleList().reshape(-1, 3, 2):
        keys = [tuple(map(float, pt)) for pt in tri]
        if all(key in ids for key in keys):
            faces.append([ids[key] for key in keys])
    faces = np.asarray(faces, np.int32).reshape(-1, 3)
    return faces[abs(signed_area(vertices[faces])) > 1.e-4]


class FaceMesh:
    def __init__(self, points, size):
        points = np.asarray(points, np.float32)
        if points.shape != (98, 2) or not np.isfinite(points).all():
            raise ValueError("캐릭터 메시에는 유효한 98점 좌표가 필요합니다.")
        self.size = size
        self.width = float(np.linalg.norm(points[0]-points[24]))
        edge = np.linspace(0, size-1, 5, dtype=np.float32)
        boundary = [(x, y) for x in edge for y in edge if x in (0, size-1) or y in (0, size-1)]
        # 이마 위쪽, 귀 바깥의 머리카락이 표정에 끌려가지 않도록 고정한다.
        guard = points[[0, 25, 28, 31, 32, 35, 38, 24]].copy()
        guard[1:-1, 1] -= .12*self.width
        guard[[0, -1], 0] += np.array([-.06, .06])*self.width
        # 외곽 가까이에 별도의 고정점을 두면 지나치게 얇은 삼각형이 누락될 수 있다.
        guard[guard < .01*size] = 0
        guard[guard > size-1-.01*size] = size-1
        self.vertices = np.vstack([points, guard, boundary]).astype(np.float32)
        self.triangles = triangulate(self.vertices, size)
        self.areas = signed_area(self.vertices[self.triangles])
        if self.width < 8 or np.sum(np.unique(self.triangles) < 98) < 12:
            raise ValueError("메시를 구성할 수 있는 서로 다른 얼굴 점이 부족합니다.")
        self.n = min(144, size)
        self._prepare_grid()

    def _prepare_grid(self):
        """무표정 기준 삼각형별 무게중심 좌표를 최초 한 번만 계산한다."""
        n = self.n
        points = self.vertices * ((n-1)/(self.size-1))
        self.ids = np.zeros((n, n, 3), np.int32)
        self.weights = np.zeros((n, n, 3), np.float32)
        for ids in self.triangles:
            tri = points[ids]
            x, y = np.floor(tri.min(0)).astype(int)
            r, b = np.ceil(tri.max(0)).astype(int)+1
            yy, xx = np.mgrid[y:b, x:r]
            a, u, v = tri[0], tri[1]-tri[0], tri[2]-tri[0]
            det = u[0]*v[1] - u[1]*v[0]
            if abs(det) < 1.e-7:
                continue
            s = ((xx-a[0])*v[1] - (yy-a[1])*v[0])/det
            t = ((yy-a[1])*u[0] - (xx-a[0])*u[1])/det
            weights = np.stack([1-s-t, s, t], axis=-1)
            inside = (weights >= -1.e-5).all(axis=-1)
            index = yy[inside], xx[inside]
            self.ids[index] = ids
            self.weights[index] = weights[inside]

    def displacement(self, e):
        """가림·치열은 부위별 렌더러가 맡고, 주변 피부·턱과 표정선은 함께 움직인다."""
        delta = np.zeros_like(self.vertices)
        opened, smile = float(max(e.mouth, e.jaw)), float(e.smile)
        jaw = np.linspace(-1, 1, 25)
        lift = np.interp(jaw, [-1, 1], [e.cheek_l, e.cheek_r])
        chin = (1-jaw**2)**2
        clearance = float((self.vertices[12, 1]-self.vertices[87, 1])/self.width)
        delta[:25, 1] = np.clip(.22*clearance, .024, .047)*opened*chin
        delta[:25, 1] -= (.008*smile+.013*lift)*np.sin(np.pi*jaw)**2
        delta[:25, 0] = jaw*(1-jaw**2)*(.018*smile-.012*opened)
        delta[:25, 0] += .035*e.jaw_shift*chin
        for brow, eye, iris, raise_by, blink, wide, tilt, cheek in (
                (25, 39, 63, e.brow_l, e.blink_l, e.wide_l, e.brow_tilt_l, e.cheek_l),
                (32, 51, 68, e.brow_r, e.blink_r, e.wide_r, -e.brow_tilt_r, e.cheek_r)):
            arch = 1 - np.linspace(-1, 1, 7)**2
            delta[brow:brow+7, 1] = -(.008+.009*arch)*raise_by
            delta[brow:brow+7, 1] += .021*tilt*np.linspace(-1, 1, 7)
            lid = np.array([.28, .8, 1., .8, .28])
            delta[eye:eye+5, 1] = lid*(.005*blink-.004*raise_by-.022*wide)
            delta[eye+6:eye+11, 1] = lid*(-.008*smile-.008*cheek-.004*blink+.009*wide)
            delta[iris:iris+5] = [.004*e.gaze_x*(1-blink), .003*e.gaze_y*(1-blink)-.003*smile]
        delta[73:78, 1] = -.003*smile
        for start, count in ((78, 12), (90, 8)):
            angle = np.arange(count)*2*np.pi/count
            corners = np.interp(np.cos(angle), [-1, 1], e.corners[::-1])
            delta[start:start+count, 0] = -(.008*smile+.005*e.stretch-.004*e.pucker)*np.cos(angle)
            delta[start:start+count, 0] += .009*e.jaw_shift
            delta[start:start+count, 1] = (.006*opened*(1-np.sin(angle))
                                            - .009*corners*np.cos(angle)**2)
        delta *= self.width
        # 매우 얇은 삼각형은 국소적으로 움직임을 줄여 접힘과 뒤집힘을 방지한다.
        for _ in range(8):
            ratio = signed_area((self.vertices+delta)[self.triangles])/self.areas
            bad = ratio < .22
            if not bad.any():
                return delta
            delta[np.unique(self.triangles[bad])] *= .5
        # 축이 거의 겹친 점이 있어도 안전한 크기까지만 이동한다.
        for _ in range(10):
            delta *= .5
            if np.all(signed_area((self.vertices+delta)[self.triangles])/self.areas >= .22):
                return delta
        return np.zeros_like(delta)

    def inverse(self, x, y, expression):
        """역투영 좌표에 메시 변위를 합성해 색상과 투명도를 같은 위치에서 읽는다."""
        d = self.displacement(expression)
        if not d.any():
            return x, y
        flow = sum(d[self.ids[..., i]] * self.weights[..., i, None] for i in range(3))
        flow = cv2.GaussianBlur(flow, (3, 3), .65)
        scale = (self.n-1)/(self.size-1)
        mx, my = x, y
        for _ in range(3):
            f = cv2.remap(flow, mx*scale, my*scale, cv2.INTER_LINEAR)
            mx, my = x-f[..., 0], y-f[..., 1]
        return mx, my

    def export(self, folder, rgb):
        """정렬된 캔버스 기준 좌표와 삼각형을 검사할 수 있도록 함께 저장한다."""
        folder.mkdir(parents=True, exist_ok=False)
        info = dict(size=self.size, coordinates="aligned_xy_pixels", landmark_count=98,
                    vertices=self.vertices.tolist(), triangles=self.triangles.tolist())
        (folder/"mesh.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        panel = rgb.copy()
        pts = np.rint(self.vertices).astype(np.int32)
        for tri in self.triangles:
            if np.all(tri < 98):
                cv2.polylines(panel, [pts[tri]], True, (14, 103, 123), 1, cv2.LINE_AA)
        panel = cv2.addWeighted(rgb, .42, panel, .58, 0)
        for i, pt in enumerate(pts[:98]):
            color = (255, 124, 148) if i >= 78 else (54, 245, 210)
            cv2.circle(panel, tuple(pt), 3, (16, 40, 53), -1, cv2.LINE_AA)
            cv2.circle(panel, tuple(pt), 2, color, -1, cv2.LINE_AA)
        Image.fromarray(panel).save(folder/"mesh.png")
