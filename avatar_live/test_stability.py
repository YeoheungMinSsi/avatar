"""고개 회전, 누락, 미세 떨림, 의도적인 표정 변화의 회귀 검사."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import __main__ as live
from .check_stability import compare
from .composite import FaceComposite, StableOutput, searching_frame
from .expression_demo import FRAME_SIZE, landmarks
from .head import HeadComposite
from .motion import DEFAULT_LIMITS, Motion
from .render import Avatar
from .test_mesh import dense_fixture
from .tracking import BoxFilter


DT = 1/30


class StabilityTests(unittest.TestCase):
    def test_box_noise_fast_shift_and_expiry(self):
        f = BoxFilter()
        rect = np.array([60., 50., 260., 290.])
        f.update(rect, DT)
        self.assertLess(f.update(rect+1, DT)[0]-rect[0], .45)
        np.testing.assert_array_equal(f.update(rect+24, DT), rect+24)
        self.assertIsNone(f.update(None, DT))
        self.assertIsNotNone(f.box)
        f.update(None, .1)
        self.assertIsNone(f.box)
        np.testing.assert_array_equal(f.update(rect+23, DT), rect+23)

    def test_composited_hold_blur_and_recovery(self):
        with TemporaryDirectory() as temp:
            avatar = Avatar(dense_fixture(Path(temp)), 256)
            frame = np.random.default_rng(4).integers(0, 256, (480, 640, 3), np.uint8)
            for cls in (FaceComposite, HeadComposite):
                with self.subTest(cls=cls):
                    swap, output, m = cls(avatar), StableOutput(), Motion(1)
                    m.step(landmarks(0), FRAME_SIZE, DT)
                    good = output.apply(swap, frame, m, DT)
                    self.assertIsNotNone(output.last)
                    self.assertFalse(np.array_equal(good, frame))
                    for _ in range(3):
                        m.step(None, FRAME_SIZE, DT)
                        self.assertTrue(m.holding)
                        np.testing.assert_array_equal(output.apply(swap, 255-frame, m, DT), good)
                    m.step(None, FRAME_SIZE, DT)
                    self.assertFalse(m.holding)
                    np.testing.assert_array_equal(output.apply(swap, frame, m, DT), searching_frame(frame))
                    self.assertIsNone(output.last)
                    m.step(landmarks(0), FRAME_SIZE, DT)
                    output.apply(swap, frame, m, DT)
                    self.assertIsNotNone(output.last)
                    m.step(None, FRAME_SIZE, DT)
                    small = frame[::2, ::2]
                    np.testing.assert_array_equal(output.apply(swap, small, m, DT), searching_frame(small))
                    self.assertIsNone(output.last)

    def test_empty_overlay_is_never_cached(self):
        with TemporaryDirectory() as temp:
            avatar = Avatar(dense_fixture(Path(temp)), 256)
            avatar.alpha = np.zeros_like(avatar.alpha)
            frame = np.random.default_rng(7).integers(0, 256, (480, 640, 3), np.uint8)
            for cls in (FaceComposite, HeadComposite):
                with self.subTest(cls=cls):
                    swap, output, m = cls(avatar), StableOutput(), Motion(1)
                    m.step(landmarks(0), FRAME_SIZE, DT)
                    np.testing.assert_array_equal(output.apply(swap, frame, m, DT), searching_frame(frame))
                    self.assertIsNone(output.last)
                    self.assertIsNone(swap.last)

    def test_options_and_no_hold(self):
        args = live.parse_args(["--hold-ms", "0", "--no-adaptive", "--pose-limits", "25", "20", "32"])
        self.assertTrue(args.no_adaptive)
        m = Motion(1, 0, hold=args.hold_ms/1000, limits=args.pose_limits)
        m.step(landmarks(0), FRAME_SIZE, DT)
        m.step(landmarks(0, angles=(28, 0, 0)), FRAME_SIZE, DT)
        self.assertTrue(m.limited)
        m.step(None, FRAME_SIZE, DT)
        self.assertFalse(m.holding or m.limited)
        self.assertIsNone(m.last_safe)

    def test_guard_freezes_shape_and_releases_with_margin(self):
        for axis, limit in enumerate(DEFAULT_LIMITS):
            for sign in (-1, 1):
                with self.subTest(axis=axis, sign=sign):
                    direction = np.eye(3)[axis]*sign
                    m = Motion(1, 0)
                    m.step(landmarks(0), FRAME_SIZE, DT)
                    safe = landmarks(6.95)
                    old = m.step(safe, FRAME_SIZE, DT)
                    self.assertGreater(old.mouth, .6)
                    for angle in (limit+8, limit-2):
                        p = landmarks(0, angles=direction*angle)+[14., 3.]
                        self.assertEqual(m.step(p, FRAME_SIZE, DT), old)
                        self.assertTrue(m.limited)
                        np.testing.assert_allclose(np.diff(m.placement, axis=0), np.diff(safe, axis=0), atol=1e-6)
                        ids = [60, 64, 68, 72]
                        np.testing.assert_allclose(m.placement[ids].mean(0), p[ids].mean(0))
                    m.step(landmarks(0, angles=direction*(limit-8)), FRAME_SIZE, DT)
                    self.assertFalse(m.limited)
                    self.assertLess(m.current.mouth, .1)

    def test_no_calibration_when_turned(self):
        m = Motion(1)
        m.step(landmarks(0, angles=(46, 0, 0)), FRAME_SIZE, DT)
        self.assertTrue(m.limited)
        self.assertIsNone(m.neutral)
        self.assertIsNone(m.placement)
        m.step(landmarks(0), FRAME_SIZE, DT)
        self.assertIsNotNone(m.neutral)
        m.reset()
        self.assertIsNone(m.last_safe)

    def test_no_smoothing(self):
        a, b = Motion(1, 0), Motion(1, 0, adaptive=False)
        for t in (0, 1, 6.9, 0):
            p = landmarks(t)
            self.assertEqual(a.step(p, FRAME_SIZE, DT), b.step(p, FRAME_SIZE, DT))

    def test_noise_and_intentional_peaks(self):
        result = compare()
        for item in result["jitter"].values():
            self.assertLess(item["adaptive"], .65*item["fixed"])
        peaks = result["peaks"]
        for name in ("blink_l", "mouth"):
            new, old = peaks["adaptive"][name], peaks["fixed"][name]
            self.assertLessEqual(abs(new["frame"]-old["frame"]), 1)
            self.assertGreater(new["value"], .95*old["value"])


if __name__ == "__main__":
    unittest.main()
