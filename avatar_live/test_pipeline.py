"""모델 가중치·카메라 없이 실행하는 표정, 분할 보정, 합성 회귀 테스트."""
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from . import __main__ as live
from .motion import Expression, FACE_3D, Motion, POSE_IDS, demo_expression, expression, measure, pose
from .render import Avatar, Teeth
from .sample import sample_rgb
from .tracking import landmark_crop

if "." in __package__:
    from ..character_segmentation.correct import Layers, read_layers, save_copy
    from ..character_segmentation.extract import teeth_template
    from ..character_segmentation.refine import refine_features
else:
    from character_segmentation.correct import Layers, read_layers, save_copy
    from character_segmentation.extract import teeth_template
    from character_segmentation.refine import refine_features


def person():
    points = np.zeros((98, 2), np.float64)
    for start, cx in ((60, 75), (68, 125)):
        a = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        points[start:start+8] = np.c_[cx+12*np.cos(a), 80+5*np.sin(a)]
    points[96:98] = [[75, 80], [125, 80]]
    points[33:51] = [100, 65]
    points[16], points[54] = [100, 163], [100, 107]
    points[76:96] = [100, 130]
    points[76], points[82] = [78, 130], [122, 130]
    return points


def fixture(path):
    rgb = sample_rgb()
    original = np.dstack((rgb, np.full(rgb.shape[:2], 255, np.uint8)))
    source = path / "input.png"
    Image.fromarray(original).save(source)
    points = np.zeros((58, 2), np.float32)
    points[0], points[8], points[16], points[45] = [113, 340], [320, 562], [528, 340], [320, 423]
    mask = np.ones((640, 640), np.uint8)
    for eye, brow, cx in ((27, 17, 222), (35, 22, 418)):
        a = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        points[eye:eye+8] = np.c_[cx+61*np.cos(a), 353+56*np.sin(a)]
        points[brow:brow+5] = np.c_[cx+np.linspace(-50, 50, 5), np.full(5, 270)]
        cv2.ellipse(mask, (cx, 353), (60, 54), 0, 0, 360, 3, -1)
        cv2.ellipse(mask, (cx, 353), (38, 47), 0, 0, 360, 4, -1)
        cv2.rectangle(mask, (cx-59, 260), (cx+59, 280), 2, -1)
    a = np.linspace(-np.pi, np.pi, 12, endpoint=False)
    points[46:] = np.c_[320+55*np.cos(a), 471+7*np.sin(a)]
    mouth = np.zeros((96, 160), np.uint8)
    cv2.rectangle(mouth, (20, 27), (141, 47), 1, -1)
    face = dict(box=[100, 175, 547, 606], landmarks=points.tolist(), fallback={})
    info = dict(size=[640, 640], image=str(source))
    return Layers(path/"old.json", info, face, rgb, original, {"face": ([0, 0], mask),
                                                              "mouth": ([240, 435], mouth)}, {})


class TrackingTests(unittest.TestCase):
    def test_pose_signs(self):
        for rot, expected in [([0, -.3, 0], [17.19, 0]), ([.25, 0, 0], [0, 14.32])]:
            camera = np.array([[500., 0., 250.], [0., 500., 250.], [0., 0., 1.]])
            xy, _ = cv2.projectPoints(FACE_3D, np.array(rot), np.array([0., 0., 450.]), camera, None)
            p = person()
            p[POSE_IDS] = xy[:, 0]
            np.testing.assert_allclose(pose(p, (500, 500))[:2], expected, atol=.1)

    def test_wink_gaze_eyebrow_and_open(self):
        p = person()
        neutral = measure(p, (200, 200))
        p[60:68, 1] = 80
        p[33:42, 1] -= 6
        p[97, 0] += 4
        p[93:96, 1] += 18
        e = expression(measure(p, (200, 200)), neutral)
        self.assertEqual((e.blink_l, e.blink_r), (1, 0))
        self.assertEqual((e.mouth, e.brow_r, e.gaze_x), (1, 0, 1))
        self.assertAlmostEqual(e.brow_l, 6 / np.linalg.norm(p[72]-p[60]) / .085)
        self.assertIsNone(measure(np.zeros((98, 2)), (200, 200)))

    def test_no_face_decay_reset_and_smoothing(self):
        m = Motion(3, .5)
        p = person()
        for _ in range(3):
            m.step(p, (200, 200), 1/30)
        self.assertIsNotNone(m.neutral)
        p[93:96, 1] += 20
        opened = m.step(p, (200, 200), 1/30)
        self.assertAlmostEqual(opened.mouth, .5)
        self.assertEqual(m.step(None, (200, 200), .03), opened)
        self.assertLess(m.step(None, (200, 200), .1).mouth, .5)
        m.reset()
        self.assertIsNone(m.neutral)
        self.assertEqual(m.current, Expression())

    def test_crop_at_border(self):
        frame = np.full((60, 80, 3), [8, 9, 20], np.uint8)
        patch_rgb, origin, side = landmark_crop(frame, (0, 0, 40, 54))
        np.testing.assert_allclose(origin+side/2, [20, 54*.61])
        self.assertTrue((patch_rgb == [20, 9, 8]).all())


class RenderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = fixture(self.root)

    def test_correction_roundtrip(self):
        original = save_copy(self.data, self.root/"one")
        data = read_layers(original)
        data.regions["mouth"][1][32:40, 60:100] = 4
        corrected = read_layers(save_copy(data, self.root/"two"))
        self.assertEqual(corrected.face["regions"]["mouth"]["parts"]["upper_teeth"]["pixels"], 320)
        self.assertEqual(read_layers(original).regions["mouth"][1].max(), 1)
        with self.assertRaises(FileExistsError):
            save_copy(data, self.root/"two")
        with self.assertRaises(ValueError):
            read_layers(original, 2)
        with patch("{}.refine_features".format(Avatar.__module__)) as refine:
            Avatar(corrected)
            refine.assert_not_called()

    def test_camera_releases_on_disconnect(self):
        args = live.parse_args(["--image", "input.png", "--no-gui", "--frames", "3"])
        with patch.object(live, "prepare"), patch.object(live, "Tracker"), patch.object(cv2, "VideoCapture") as camera:
            cap = camera.return_value
            cap.get.return_value = 30
            cap.read.return_value = (False, None)
            with self.assertRaises(RuntimeError):
                live.run(args)
            cap.release.assert_called_once()

    def test_refine_brows_and_lashes(self):
        mask = self.data.regions["face"][1]
        before = mask.copy()
        refine_features(self.data.rgb, mask, np.array(self.data.face["landmarks"]))
        self.assertLess((mask == 2).sum(), (before == 2).sum())
        self.assertGreater((mask == 3).sum(), (before == 3).sum())
        self.assertEqual(mask[268, 222], 2)

    def test_render_commands_and_nose(self):
        a = Avatar(self.data, size=256)
        self.assertFalse(a.warnings)
        base = a.render(Expression())
        self.assertEqual(base.shape, (256, 256, 3))
        self.assertEqual(base.dtype, np.uint8)
        for t in (.65, 1.45, 2.7, 4.5):
            self.assertFalse(np.array_equal(base, a.render(demo_expression(t))))
        for angle in (9.99, 10, -10):
            command = Expression(pitch=angle)
            a.nose = "auto"
            auto = a.render(command)
            a.nose = "hide"
            self.assertEqual(np.array_equal(auto, a.render(command)), abs(angle) < 10)

    def test_absent_features_stay_still(self):
        for _, mask in self.data.regions.values():
            mask.fill(1)
        self.data.regions["mouth"][1].fill(0)
        a = Avatar(self.data, 256)
        self.assertEqual(len(a.warnings), 5)
        np.testing.assert_array_equal(a.render(Expression()), a.render(Expression(blink_l=1, brow_r=1, mouth=1)))

    def test_single_fang_stays_on_left(self):
        tooth = np.zeros((40, 120, 4), np.uint8)
        tooth[12:25, 22:33] = 255
        upper = Teeth(tooth, False, (10, 110))
        self.assertLess(upper.right, 0)
        self.assertAlmostEqual(upper.right-upper.left, .22)

    def test_templates_only_visible_inside_open_mouth(self):
        a = Avatar(self.data, 256)
        self.data.extras = {k: np.array(v) for k,v in teeth_template("shark").items()}
        b = Avatar(self.data, 256)
        np.testing.assert_array_equal(a.render(Expression()), b.render(Expression()))
        e = Expression(mouth=1)
        self.assertFalse(np.array_equal(a.render(e), b.render(e)))

    def test_demo_never_opens_camera(self):
        path = save_copy(self.data, self.root/"parts")
        args = live.parse_args(["--layers", str(path), "--no-gui", "--demo", "--frames", "4"])
        with patch.object(cv2, "VideoCapture") as cap:
            live.run(args)
            cap.assert_not_called()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            live.parse_args(["--image", "a.png", "--no-gui"])


if __name__ == "__main__":
    unittest.main()
