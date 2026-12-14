"""머리 분할, 강체 배치, 머리카락과 목·배경 합성 검증."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import __main__ as live
from .composite import FaceComposite, searching_frame
from .head import HeadComposite, HairMotion, _clean_background, _neck_shadow
from .motion import Expression
from .render import Avatar
from .test_composite import face_points
from .test_pipeline import fixture

if "." in __package__:
    from ..character_segmentation.correct import read_layers, save_copy
    from ..character_segmentation.head import refine_head
    from ..character_segmentation.prepare_dataset import head_labels
else:
    from character_segmentation.correct import read_layers, save_copy
    from character_segmentation.head import refine_head
    from character_segmentation.prepare_dataset import head_labels


def head_fixture(folder):
    data = fixture(folder)
    mask = np.zeros((640, 640), np.uint8)
    cv2.ellipse(mask, (320, 298), (240, 266), 0, 0, 360, 2, -1)
    cv2.ellipse(mask, (320, 350), (193, 210), 0, 0, 360, 1, -1)
    for x in (117, 523):
        cv2.ellipse(mask, (x, 382), (29, 45), 0, 0, 360, 3, -1)
    data.regions["head"] = ([0, 0], mask)
    a = np.linspace(0, np.pi, 17)
    data.face["landmarks"][:17] = np.c_[320-206*np.cos(a), 340+220*np.sin(a)].tolist()
    data.face["landmarks"][43:45] = [[228, 353], [412, 353]]
    return data


class HeadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = head_fixture(self.root)

    def test_parse_and_refine_masks(self):
        np.testing.assert_array_equal(head_labels(np.arange(11)), [0, 3, 1, 2, 1, 1, 1, 1, 1, 1, 0])
        mask = self.data.regions["head"][1]
        mask[570:610, 295:350] = 3
        alpha = self.data.original[..., 3].copy()
        alpha[:, :110] = 0
        out = refine_head(self.data.rgb, mask, np.array(self.data.face["landmarks"]), alpha)
        self.assertFalse(out[:, :110].any())
        self.assertEqual(out[385, 520], 3)
        self.assertEqual(out[595, 320], 0)
        self.assertEqual(out[85, 290], 2)

    def test_corrected_head_round_trip_and_legacy_mode(self):
        path = save_copy(self.data, self.root/"corrected")
        data = read_layers(path)
        np.testing.assert_array_equal(data.regions["head"][1], self.data.regions["head"][1])
        with patch.object(live, "load_model") as load:
            new = live.prepare(live.parse_args(["--layers", str(path), "--size", "256"]))
            old = live.prepare(live.parse_args(["--layers", str(path), "--face-only"]))
            load.assert_not_called()
        self.assertIsInstance(live.make_composite(new, 1., .5), HeadComposite)
        self.assertIsInstance(live.make_composite(old, 1., .5), FaceComposite)
        self.assertTrue(np.all((new.points >= 0) & (new.points < 256)))

    def test_old_layers_not_overwritten(self):
        self.data.regions.pop("head")
        path = save_copy(self.data, self.root/"legacy")
        before = path.read_bytes()
        with patch.object(live, "head_weights", return_value="old.pt"), patch.object(live, "load_model"), \
                patch.object(live, "head_region", return_value=([0, 0], np.ones((640,640), np.uint8))):
            upgraded = live.prepare(live.parse_args(["--layers", str(path)]))
        self.assertIsNotNone(upgraded.head)
        self.assertEqual(path.read_bytes(), before)

    def test_uniform_scale_and_aspect(self):
        avatar = Avatar(self.data, 256)
        comp = HeadComposite(avatar, smooth=0.)
        pts = face_points()
        neutral = comp.placement(pts, .03)
        moved = comp.placement(pts*1.2 + [44, 35], .03)
        self.assertAlmostEqual(moved[2]/neutral[2], 1.2)
        np.testing.assert_allclose(moved[:2], neutral[:2]*1.2+[44,35])
        # 얼굴 양 옆의 곡선과 입 폭은 캐릭터 턱선을 변형하지 않는다.
        frame = np.full((240, 360, 3), 92, np.uint8)
        comp.reset()
        first = comp.apply(frame, pts, Expression())
        pts[2:15, 0] += 17
        pts[76, 0] -= 12
        np.testing.assert_array_equal(first, comp.apply(frame, pts, Expression()))

    def test_depth_and_spring(self):
        spring = HairMotion()
        self.assertEqual(spring.step(0, .03), 0)
        self.assertLess(spring.step(.35, .03), 0)
        for _ in range(70):
            value = spring.step(.35, .03)
        self.assertLess(abs(value), .001)
        avatar = Avatar(self.data, 256)
        comp = HeadComposite(avatar)
        original, alpha = comp.rig.project(Expression(), 1/30)
        rotated, turned = comp.rig.project(Expression(yaw=28, pitch=-14), 1/30, np.float64(.3))
        self.assertGreater(np.abs(alpha-turned).sum(), 100)
        self.assertFalse(np.array_equal(original, rotated))
        still = HeadComposite(avatar, hair_motion=False).rig
        plain, _ = still.project(Expression(), .03, .5)
        np.testing.assert_array_equal(original, plain)

    def test_motion_loss_and_clipping(self):
        comp = HeadComposite(Avatar(self.data, 256))
        rng = np.random.default_rng(12)
        frame = rng.integers(0, 256, (240, 360, 3), np.uint8)
        for offset in (0, 3, 8, -84):
            out = comp.apply(frame, face_points()+[offset, 0], Expression(mouth=.6, yaw=19))
            self.assertEqual(out.shape, frame.shape)
            self.assertFalse(np.array_equal(out, frame))
            np.testing.assert_array_equal(out[:, -40:], frame[:, -40:])
        self.assertIsNotNone(comp.last)
        np.testing.assert_array_equal(comp.apply(frame, None, Expression()), searching_frame(frame))
        self.assertIsNone(comp.last)

    def test_neck_and_optional_background(self):
        frame = np.full((280, 360, 3), [94, 146, 181], np.uint8)
        plate = np.zeros_like(frame)
        _clean_background(frame, plate, (160, 130), 0., 100.)
        self.assertFalse(frame[90, 160].any())
        np.testing.assert_array_equal(frame[190, 160], [94, 146, 181])
        alpha = np.zeros(frame.shape[:2], np.float32)
        alpha[:190] = 1.
        _neck_shadow(frame, alpha, np.array([160., 190.]), 100., None)
        self.assertLess(frame[191, 160, 2], 181)
        np.testing.assert_array_equal(frame[-1, -1], [94, 146, 181])


if __name__ == "__main__":
    unittest.main()
