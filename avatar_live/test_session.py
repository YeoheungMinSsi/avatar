"""가중치·창·웹캠 없이 데스크톱 앱의 입력 순서와 자원 해제를 검사한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from . import __main__ as live
from . import session, tracking
from .composite import searching_frame
from .expression_demo import landmarks
from .render import Avatar
from .session import LiveSession, show_landmarks
from .test_mesh import dense_fixture


class LiveSessionTests(unittest.TestCase):
    def setUp(self):
        self.session = LiveSession()
        self.addCleanup(self.session.stop)
        self.camera = MagicMock()
        self.frame = np.random.default_rng(44).integers(0, 256, (480, 640, 3), np.uint8)
        self.camera.read.return_value = True, self.frame
        self.capture = self.enterContext(patch.object(cv2, "VideoCapture", return_value=self.camera))
        self.tracker = self.enterContext(patch.object(tracking, "Tracker")).return_value
        self.tracker.device = "cpu"
        self.tracker.detect.return_value = landmarks(0), .96

    def load_sample(self):
        with TemporaryDirectory() as tmp:
            sample = Avatar(dense_fixture(Path(tmp)), 256)
            with patch.object(live, "prepare", return_value=sample) as prepare:
                preview = self.session.load(Path("내 캐릭터.png"), [2, 3, 450, 540])
                options = prepare.call_args.args[0]
                self.assertTrue(options.no_gui)
                self.assertEqual(options.image.name, "내 캐릭터.png")
                self.assertEqual(options.box, [2, 3, 450, 540])
                self.assertFalse(prepare.call_args.kwargs["layer_dir"].parent.exists())
                self.assertEqual(preview.size, (256, 256))

    def test_camera_first_and_switch_views(self):
        self.assertEqual(self.session.start(1), "CPU")
        self.capture.assert_called_once_with(1)
        raw, _ = self.session.frame("points", 1.)
        self.assertEqual(raw.size, (640, 480))
        np.testing.assert_array_equal(self.tracker.detect.call_args.args[0], self.frame[:, ::-1])
        self.load_sample()
        result, _ = self.session.frame("swap", 1.2)
        self.assertEqual(result.size, raw.size)
        self.assertEqual(self.session.swap.scale, 1.2)
        self.assertIsNotNone(self.session.output.last)
        portrait, _ = self.session.frame("avatar", 1.)
        self.assertEqual(portrait.size, (256, 256))
        self.assertIsNone(self.session.output.last)
        self.session.reset()
        self.assertIsNone(self.session.motion.neutral)
        self.assertIsNotNone(self.session.swap)

    def test_image_first_failed_replacement_preserves_character(self):
        self.load_sample()
        self.capture.assert_not_called()
        old = self.session.swap
        with patch.object(live, "prepare", side_effect=ValueError("invalid")):
            with self.assertRaises(ValueError):
                self.session.load(Path("empty.png"))
        self.assertIs(self.session.swap, old)
        self.session.start(0)
        self.tracker.detect.return_value = None, 0.
        result, _ = self.session.frame("swap", 1.)
        expected = cv2.cvtColor(searching_frame(cv2.flip(self.frame, 1)), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(np.asarray(result), expected)

    def test_bad_camera_is_released(self):
        self.camera.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            self.session.start(3)
        self.assertIsNone(self.session.cap)
        self.camera.release.assert_called_once()

    def test_status_depends_on_frame_actually_shown(self):
        self.load_sample()
        self.session.start(0)
        with patch.object(session, "time") as clock:
            clock.perf_counter.side_effect = [i/30 for i in range(7)]
            self.session.frame("points", 1.)
            self.tracker.detect.return_value = None, 0.
            blurred, status = self.session.frame("swap", 1.)
            self.assertTrue(self.session.motion.holding)
            self.assertFalse(self.session.output.held)
            self.assertIn("화면 흐림", status)
            expected = cv2.cvtColor(searching_frame(cv2.flip(self.frame, 1)), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(np.asarray(blurred), expected)
            self.tracker.detect.return_value = landmarks(0), .99
            prior, _ = self.session.frame("swap", 1.)
            self.tracker.detect.return_value = None, 0.
            held, status = self.session.frame("swap", 1.)
            self.assertTrue(self.session.output.held)
            self.assertIn("직전 모습", status)
            np.testing.assert_array_equal(np.asarray(held), np.asarray(prior))
            self.camera.read.return_value = True, self.frame[::2, ::2]
            _, status = self.session.frame("swap", 1.)
            self.assertIn("화면 흐림", status)
            _, status = self.session.frame("avatar", 1.)
            self.assertIn("직전 표정", status)
            _, status = self.session.frame("points", 1.)
            self.assertNotIn("유지", status)

    def test_stop_and_restart(self):
        self.session.start(0)
        self.session.stop()
        self.session.stop()
        self.camera.release.assert_called_once()
        self.session.start(1)
        self.camera.read.return_value = False, None
        with self.assertRaises(RuntimeError):
            self.session.frame("points", 1.)
        self.session.stop()
        self.assertEqual(self.camera.release.call_count, 2)

    def test_overlay_requires_valid_points(self):
        for bad in (None, np.zeros((68, 2)), np.full((98, 2), np.nan)):
            self.assertIs(show_landmarks(self.frame, bad), self.frame)
        overlay = show_landmarks(self.frame, landmarks(0))
        self.assertFalse(np.array_equal(overlay, self.frame))


if __name__ == "__main__":
    unittest.main()
