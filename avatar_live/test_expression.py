"""카메라·학습 가중치 없이 표정 분리, 원화 곡선과 깊이별 합성을 검사한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import __main__ as live
from .expression_demo import FRAME_SIZE, landmarks
from .head import HeadComposite, HeadRig
from .motion import Expression, Motion, expression, measure, pose
from .render import Avatar
from .test_mesh import dense_fixture

if "." in __package__:
    from ..character_segmentation.correct import save_copy
else:
    from character_segmentation.correct import save_copy


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.neutral = measure(landmarks(0), FRAME_SIZE)

    def at(self, t):
        return expression(measure(landmarks(t), FRAME_SIZE), self.neutral)

    def test_left_and_right_are_independent(self):
        left, right = self.at(2.75), self.at(3.75)
        self.assertGreater(left.corner_l, .8)
        self.assertGreater(right.corner_r, .8)
        self.assertEqual((left.corner_r, right.corner_l), (0., 0.))
        self.assertGreater(left.cheek_l, left.cheek_r)
        self.assertEqual((left.mouth, right.mouth), (0., 0.))

    def test_width_and_openness_are_independent(self):
        wide, narrow, opened = self.at(4.75), self.at(5.82), self.at(6.95)
        self.assertGreater(wide.stretch, .6)
        self.assertGreater(narrow.pucker, .9)
        self.assertGreater(opened.mouth, .7)
        self.assertGreater(opened.jaw, .5)
        self.assertEqual((narrow.stretch, wide.pucker, opened.pucker), (0., 0., 0.))

    def test_pose_ignores_speaking(self):
        points = landmarks(8.5)
        baseline = pose(points, FRAME_SIZE)
        self.assertAlmostEqual(baseline[0], 25., delta=1.)
        points[16] += [3, 13]
        points[76:96, 1] += 11
        np.testing.assert_allclose(pose(points, FRAME_SIZE), baseline, atol=1e-6)
        self.assertAlmostEqual(self.at(6.95).pitch, 0., delta=.01)
        self.assertLess(self.at(10.5).pucker, .1)

    def test_eyes_hold_last_gaze_then_reset(self):
        motion = Motion(1, 0.)
        motion.step(landmarks(0), FRAME_SIZE, 1/30)
        gazing = motion.step(landmarks(2.), FRAME_SIZE, 1/30)
        closed = motion.step(landmarks(1.), FRAME_SIZE, 1/30)
        self.assertGreater(gazing.gaze_x, .1)
        self.assertEqual(closed.blink_l, 1.)
        self.assertEqual(closed.gaze_x, gazing.gaze_x)
        self.assertEqual(motion.step(None, FRAME_SIZE, .2), Expression())


class DrawingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.data = dense_fixture(self.folder)
        self.a = Avatar(self.data, 256)

    def test_lids_iris_and_inside_mouth_used(self):
        self.assertIsNotNone(self.a.mouth.lips)
        self.assertIsNotNone(self.a.eyes[0].lids)
        wide = self.a.mouth.lips.dimensions(Expression(stretch=1), 100)
        round_lips = self.a.mouth.lips.dimensions(Expression(pucker=1), 100)
        self.assertGreater(wide[0], round_lips[0])
        left = self.a.render(Expression(corner_l=1), posed=False)
        right = self.a.render(Expression(corner_r=1), posed=False)
        self.assertGreater(np.count_nonzero(left != right), 15)
        blink = self.a.render(Expression(blink_l=1), posed=False)
        self.assertFalse(np.array_equal(blink, self.a.render(Expression(), posed=False)))

    def test_soft_mouth_and_nose_transition(self):
        def frame(**kwargs):
            return self.a.render(Expression(**kwargs), posed=False).astype(float)
        self.assertLess(np.abs(frame(mouth=.0249)-frame(mouth=.0251)).mean(), .01)
        base = frame()
        np.testing.assert_array_equal(base, frame(yaw=9.99))
        partial = np.abs(base-frame(yaw=-12.5)).sum()
        self.assertGreater(partial, 0)
        self.assertLess(partial, np.abs(base-frame(yaw=15)).sum())
        self.a.nose = "hide"
        np.testing.assert_array_equal(base, frame(yaw=25))

    def test_separate_depth_and_opaque_edges(self):
        a = self.a
        rig = HeadRig(a)
        layers = rig.layers
        self.assertTrue(layers.front.any() and layers.back.any() and layers.ears.any())
        np.testing.assert_array_equal(layers.front | layers.back | layers.face | layers.ears, a.head != 0)
        x, y = rig.x*rig.width, rig.y*rig.width
        for mx, my in layers.maps(x, y, 0., 0., 0.):
            np.testing.assert_array_equal(mx, x)
            np.testing.assert_array_equal(my, y)
        rear, face, front = layers.maps(x, y, .45, -.2, .1)
        self.assertGreater(np.abs(rear[0]-face[0]).max(), 1.)
        self.assertGreater(np.abs(front[0]-face[0]).max(), 1.)
        for angle in (-38., 0., 38.):
            _, alpha = rig.project(Expression(yaw=angle, pitch=20), 1/30)
            self.assertTrue(np.isfinite(alpha).all())
            self.assertTrue((alpha[100:155, 100:155] > .95).all())

    def test_jaw_does_not_resize_head(self):
        comp = HeadComposite(self.a, smooth=0.)
        before = comp.placement(landmarks(0), 1/30)
        after = comp.placement(landmarks(6.95), 1/30, opened=.8)
        np.testing.assert_allclose(before, after)

    def test_demo_flags_and_legacy_switches(self):
        path = save_copy(self.data, self.folder/"layers")
        args = live.parse_args(["--layers", str(path), "--demo-expressions", "--no-gui", "--frames", "3",
                                "--no-blendshapes", "--no-depth-layers", "--no-mesh"])
        avatar = live.prepare(args)
        self.assertIsNone(avatar.mesh)
        self.assertIsNone(HeadRig(avatar).layers)
        self.assertIsNone(avatar.eyes[0].lids)
        self.assertIsNone(avatar.mouth.lips)
        with patch.object(live.cv2, "VideoCapture") as cap:
            live.run(args)
            cap.assert_not_called()
