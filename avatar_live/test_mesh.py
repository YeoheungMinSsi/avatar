"""가중치나 카메라 없이 캐릭터 98점과 두 합성 경로를 확인한다."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import __main__ as live
from .composite import FaceComposite
from .head import HeadRig
from .mesh import FaceMesh, signed_area
from .motion import Expression, demo_expression
from .render import Avatar
from .test_composite import face_points
from .test_head import head_fixture

if "." in __package__:
    from ..character_landmark import COMMON58
    from ..character_landmark.dense98 import INTERPOLATION98
    from ..character_segmentation.correct import save_copy
else:
    from character_landmark import COMMON58
    from character_landmark.dense98 import INTERPOLATION98
    from character_segmentation.correct import save_copy


def dense_fixture(root):
    data = head_fixture(root)
    p = np.array(data.face["landmarks"])
    for i in (27, 35):
        p[i:i+8] = np.roll(p[i:i+8], -1, axis=0)
    data.face["landmarks"] = (INTERPOLATION98 @ p).tolist()
    return data


class MeshTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = dense_fixture(self.root)
        self.avatar = Avatar(self.data, 256)
        self.mesh = self.avatar.mesh

    def test_grid_and_neutral_identity(self):
        np.testing.assert_array_equal(self.avatar.landmarks[COMMON58], self.avatar.points)
        np.testing.assert_allclose(self.mesh.weights.sum(-1), 1, atol=1.e-5)
        x, y = self.avatar.xx, self.avatar.yy
        mx, my = self.mesh.inverse(x, y, Expression())
        np.testing.assert_array_equal(mx, x)
        np.testing.assert_array_equal(my, y)
        np.testing.assert_array_equal(self.avatar.render(Expression()),
                                      Avatar(self.data, 256, mesh=False).render(Expression()))

    def test_extremes_do_not_invert_triangles(self):
        m = self.mesh
        motions = [demo_expression(t) for t in np.arange(0, 6, .04)]
        motions += [Expression(1, 0, 1, s, 1, -1, s, -1) for s in (-1, 1)]
        for e in motions:
            delta = m.displacement(e)
            np.testing.assert_array_equal(delta[98:], 0)
            ratio = signed_area((m.vertices+delta)[m.triangles])/m.areas
            self.assertGreaterEqual(ratio.min(), .2199)
        self.assertGreater(m.displacement(Expression(mouth=1))[12, 1], 1)
        self.assertLess(m.displacement(Expression(smile=1))[78, 0], 0)
        self.assertGreater(m.displacement(Expression(gaze_x=1))[63, 0], 0)

    def test_closed_lips_and_invalid_data(self):
        p = self.avatar.landmarks.copy()
        p[90:98] = p[78]
        p[35, 1] = .12*self.mesh.width + .1
        m = FaceMesh(p, 256)
        self.assertEqual(m.vertices[103, 1], 0)
        np.testing.assert_allclose(m.weights.sum(-1), 1, atol=1.e-5)
        self.assertTrue(np.isfinite(m.displacement(Expression(mouth=1))).all())
        with self.assertRaises(ValueError):
            FaceMesh(np.zeros_like(p), 256)
        with self.assertRaises(ValueError):
            FaceMesh(p[:58], 256)

    def test_head_and_face_composite(self):
        rig = HeadRig(self.avatar)
        e = Expression(mouth=1, smile=.75)
        _, a = rig.project(Expression(), 1/30)
        rgb, b = rig.project(e, 1/30)
        self.assertGreater(np.abs(a-b).sum(), 10.)
        self.assertEqual(rgb.shape, (256, 256, 3))
        frame = np.zeros((240, 320, 3), np.uint8)
        result = FaceComposite(self.avatar).apply(frame, face_points(), e)
        self.assertTrue(result.any())
        self.assertFalse(frame.any())

    def test_saved_layers_and_opt_out(self):
        out = self.root/"mesh"
        layers = save_copy(self.data, self.root/"parts")
        base = ["--layers", str(layers), "--demo", "--no-gui", "--frames", "2"]
        live.run(live.parse_args(base+["--mesh-out", str(out)]))
        self.assertTrue((out/"mesh.png").is_file())
        info = json.loads((out/"mesh.json").read_text(encoding="utf-8"))
        self.assertEqual(info["landmark_count"], 98)
        self.assertTrue(info["triangles"])
        self.assertIsNone(live.prepare(live.parse_args(base+["--no-mesh"])).mesh)


if __name__ == "__main__":
    unittest.main()
