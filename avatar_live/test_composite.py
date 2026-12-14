"""캐릭터 선택과 실시간 얼굴 교체를 카메라 없이 검증한다."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from . import __main__ as live
from .composite import FaceComposite, searching_frame
from .motion import Expression
from .picker import choose_box
from .render import Avatar
from .test_pipeline import fixture, person


def face_points():
    p = person()
    angle = np.linspace(0, np.pi, 33)
    p[:33] = np.c_[100-68*np.cos(angle), 78+85*np.sin(angle)]
    return p


class CompositeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        data = fixture(Path(temp.name))
        angle = np.linspace(0, np.pi, 17)
        data.face["landmarks"][:17] = np.c_[320-207*np.cos(angle), 340+222*np.sin(angle)].tolist()
        cls.avatar = Avatar(data, size=256)

    def setUp(self):
        self.swap = FaceComposite(self.avatar)
        self.frame = np.full((240, 360, 3), (15, 30, 53), np.uint8)
        self.p = face_points()

    def test_only_face_and_origin_unchanged(self):
        original = self.frame.copy()
        out = self.swap.apply(self.frame, self.p, Expression())
        np.testing.assert_array_equal(self.frame, original)
        np.testing.assert_array_equal(out[:, 185:], self.frame[:, 185:])
        np.testing.assert_array_equal(out[190:], self.frame[190:])
        self.assertEqual(out.shape, self.frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(out[105, 100, 2], out[105, 100, 0])
        self.assertGreater((out != original).any(axis=2).sum(), 12000)

    def test_follows_position_scale_and_clipping(self):
        def pixels(points):
            return (self.swap.apply(self.frame, points, Expression()) != self.frame).any(2)
        moved = pixels(self.p + [140, 0])
        self.assertFalse(moved[90, 100])
        self.assertTrue(moved[90, 240])
        self.swap.scale = 1.2
        self.assertGreater(pixels(self.p).sum(), moved.sum())
        self.assertTrue(pixels(self.p - [110, 10])[:, 0].any())
        self.assertFalse(pixels(self.p - [110, 10])[:, -1].any())
        self.assertTrue(pixels((self.p-100)*3+[180, 120])[120, 180])

    def test_expression_and_roll_applied_once(self):
        base = self.swap.apply(self.frame, self.p, Expression())
        rolled = self.swap.apply(self.frame, self.p, Expression(roll=22))
        np.testing.assert_array_equal(base, rolled)
        for command in (Expression(blink_l=1), Expression(mouth=.8), Expression(yaw=12)):
            self.assertFalse(np.array_equal(base, self.swap.apply(self.frame, self.p, command)))
        rot = cv2.getRotationMatrix2D((100, 100), 26, 1)
        rotated = self.p @ rot[:, :2].T + rot[:, 2]
        self.assertFalse(np.array_equal(base, self.swap.apply(self.frame, rotated, Expression())))

    def test_no_face_and_invalid_face_reset(self):
        frame = np.random.default_rng(33).integers(0, 255, self.frame.shape, np.uint8)
        for missing in (None, np.zeros_like(self.p), np.full_like(self.p, np.nan)):
            self.swap.apply(frame, self.p, Expression())
            blurred = self.swap.apply(frame, missing, Expression())
            self.assertIsNone(self.swap.last)
            self.assertLess(blurred.std(), frame.std()/5)
            np.testing.assert_array_equal(blurred, searching_frame(frame))

    def test_selection_cancel_before_camera(self):
        with patch.object(live, "choose_image", return_value=None), patch.object(cv2, "VideoCapture") as cap:
            live.run(live.parse_args([]))
            cap.assert_not_called()

    def test_pick_and_switch(self):
        args = live.parse_args(["--image", "old.png", "--reference", "old_ref.png"])
        with patch.object(live, "choose_image", return_value=None):
            self.assertIs(live.change_character(args, self.swap), self.swap)
        path = Path("새 그림.png")
        with patch.object(live, "choose_image", return_value=path), patch.object(live, "extract_image") as extract, \
                patch.object(live, "read_layers"), patch.object(live, "Avatar", return_value=self.avatar):
            other = live.change_character(args, self.swap)
            self.assertIsNot(other, self.swap)
            options = extract.call_args.args[0]
            self.assertEqual(options.image, path)
            self.assertIsNone(options.reference)
            self.assertTrue(options.no_gui)
        with patch.object(live, "prepare", side_effect=ValueError("분할 실패")):
            self.assertIs(live.change_character(args, other), other)

    def test_pick_box_mapping(self):
        with patch.object(cv2, "selectROI", return_value=(110, 22, 550, 330)), patch.object(cv2, "destroyWindow"):
            self.assertEqual(choose_box(Image.new("RGB", (2200, 1200))), [220, 44, 1320, 704])

    def test_headless_requires_source_and_explicit_composite_output(self):
        with redirect_stderr(io.StringIO()):
            for argv in (["--no-gui", "--frames", "1"], ["--demo", "--composite-output", "test.mp4"],
                         ["--output", "a.mp4", "--composite-output", "b.mp4"]):
                with self.assertRaises(SystemExit):
                    live.parse_args(argv)

    def test_default_view_and_camera_release(self):
        args = live.parse_args(["--image", "input.png", "--frames", "4", "--calibration", "1"])
        with patch.object(live, "prepare", return_value=self.avatar), patch.object(live, "Tracker") as tracker, \
                patch.object(cv2, "VideoCapture") as camera, patch.object(cv2, "namedWindow"), \
                patch.object(cv2, "getWindowProperty", return_value=1), patch.object(cv2, "destroyAllWindows"), \
                patch.object(cv2, "imshow") as show, patch.object(cv2, "waitKey", side_effect=map(ord, "hddq")):
            camera.return_value.get.return_value = 30
            camera.return_value.read.return_value = (True, self.frame)
            tracker.return_value.detect.return_value = self.p, .91
            live.run(args)
            views = [call.args[1] for call in show.call_args_list]
            self.assertEqual([im.shape[:2] for im in views], [(240, 360), (256, 256), (332, 512), (240, 360)])
            self.assertFalse(np.array_equal(views[0], self.frame))
            camera.return_value.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
