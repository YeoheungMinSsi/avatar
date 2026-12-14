"""치열 분류와 자동 개수, 입술 뒤의 치아 표시를 카메라 없이 검사한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from PIL import Image

from .detect_image import save_fallback
from .extract import teeth_template
from .teeth import ROWS, analyze, estimate_count, mouth_ratio

if "." in __package__:
    from ..avatar_live.__main__ import parse_args
    from ..avatar_live.motion import Expression
    from ..avatar_live.render import Teeth, tooth_exposure
else:
    from avatar_live.__main__ import parse_args
    from avatar_live.motion import Expression
    from avatar_live.render import Teeth, tooth_exposure


def profile(style, count=7):
    a = np.zeros((160, 320), np.uint8)
    for i, layer in enumerate(teeth_template(style, count).values(), 4):
        a[np.array(layer)[..., 3] > 0] = i
    rgb = np.full((170, 350, 3), [240, 231, 226], np.uint8)
    return analyze(((11, 5), a), rgb)


class TeethTests(unittest.TestCase):
    def test_shallow_periodic_teeth_need_visible_evidence(self):
        def classify(periods, brightness=230, width=100):
            phase = np.arange(width)*2*np.pi*periods/width
            depth = 16 + np.rint(np.sin(phase)*1.25)
            labels = (np.arange(28)[:, None] < depth).astype(np.uint8)*4
            rgb = np.full((*labels.shape, 3), brightness, dtype=np.uint8)
            return analyze(((0, 0), labels), rgb)["rows"]["upper_teeth"]

        row = classify(7)
        self.assertEqual(row["style"], "shark")
        self.assertEqual(row["evidence"], "periodicity")
        self.assertFalse(row["tips"])
        self.assertNotEqual(classify(2)["style"], "shark")
        self.assertNotEqual(classify(7, brightness=145)["style"], "shark")
        self.assertNotEqual(classify(7, width=32)["style"], "shark")

    def test_shape_and_tip_measurements(self):
        for style, n in (("normal", 0), ("single", 1), ("double", 2), ("shark", 7)):
            desc = profile(style)
            self.assertEqual(desc["style"], style)
            tips = desc["rows"]["upper_teeth"]["tips"]
            self.assertEqual(len(tips), n)
            for tip in tips:
                self.assertTrue(0 < tip["width"] < .25)
                self.assertTrue(0 < tip["height"] < .3)
                self.assertTrue(11 <= tip["tip_px"][0] < 331)
                self.assertTrue(5 <= tip["tip_px"][1] < 165)
            if style == "double":
                self.assertEqual([t["side"] for t in tips], ["left", "right"])
                self.assertAlmostEqual(tips[0]["x"], .16, delta=.02)

    def test_width_normalization_and_mean(self):
        p = np.zeros((58, 2), np.float32)
        p[16] = [400, 0]
        p[52] = [120, 0]
        width = mouth_ratio(p)
        self.assertAlmostEqual(mouth_ratio(p*3+60), width)
        self.assertEqual(estimate_count(width)["count"], 5)
        self.assertEqual(estimate_count(.36)["count"], 6)
        with TemporaryDirectory() as root:
            f = Path(root)/"test.json"
            rows = [dict(image="a", count=5, ratio=.2), dict(image="b", count=9, ratio=.4)]
            f.write_text(json.dumps(dict(samples=rows)), encoding="utf-8")
            self.assertEqual(estimate_count(.3, f)["count"], 7)
            self.assertEqual(estimate_count(.6, f)["count"], 14)
            rows.append(rows[0])
            f.write_text(json.dumps(dict(samples=rows)), encoding="utf-8")
            with self.assertRaises(ValueError):
                estimate_count(.3, f)

    def test_auto_only_on_confirmed_row(self):
        upper = dict(upper_teeth=dict(file="upper.png"))
        layers = dict(mouth=dict(parts=upper))
        with TemporaryDirectory() as root:
            folder = Path(root)
            for style in ("normal", "single", "double"):
                self.assertFalse(save_fallback(folder, layers, "auto", 6, teeth=profile(style)))
            teeth = profile("shark")
            self.assertFalse(save_fallback(folder, {}, "auto", 6, teeth=teeth))
            self.assertFalse(save_fallback(folder, layers, "preserve", 6, teeth=teeth))
            result = save_fallback(folder, layers, "auto", 6, teeth=teeth)
            self.assertEqual(list(result), ["upper_teeth"])
            self.assertEqual(result["upper_teeth"]["count"], 6)
            with Image.open(folder/result["upper_teeth"]["file"]) as f:
                rgba = np.array(f)
            np.testing.assert_array_equal(rgba[rgba[..., 3] > 0][0, :3], [240, 231, 226])
            ref = dict(parts=upper)
            result = save_fallback(folder, {}, "auto", 5, ref, ref_teeth=teeth)
            self.assertEqual(result[ROWS[0]]["based_on"], "reference")
            ref_only = save_fallback(folder, {}, "auto", None, ref, ref_teeth=profile("single"))
            self.assertEqual(ref_only[ROWS[0]]["source"], "reference")

    def test_no_invention_when_closed_or_noisy(self):
        self.assertEqual(analyze(None)["style"], "none")
        small = np.zeros((12, 18), np.uint8)
        small[1:3, 2:15:2] = 4
        self.assertEqual(analyze(((0, 0), small))["style"], "unknown")
        args = parse_args([])
        self.assertEqual(args.teeth_style, "auto")
        self.assertIsNone(args.tooth_count)
        self.assertEqual(parse_args(["--tooth-count", "11"]).tooth_count, 11)

    def test_independent_lips_and_pucker(self):
        for lower in (False, True):
            levels = [tooth_exposure(Expression(mouth=v), lower) for v in np.linspace(0, 1, 21)]
            self.assertTrue(np.all(np.diff(levels) >= 0))
            self.assertEqual(tooth_exposure(Expression(mouth=.1, smile=1, upper_lip=1), lower), 0)
            base = tooth_exposure(Expression(mouth=.5), lower)
            self.assertLess(tooth_exposure(Expression(mouth=.5, pucker=1), lower), base)
            self.assertGreater(tooth_exposure(Expression(mouth=.5, upper_lip=1-lower,
                                                        lower_lip=float(lower)), lower), base)
            self.assertEqual(tooth_exposure(Expression(mouth=.5, upper_lip=float(lower),
                                                      lower_lip=1-lower), lower), base)
        self.assertGreater(tooth_exposure(Expression(mouth=.5, smile=1), False),
                           tooth_exposure(Expression(mouth=.5), False))

    def test_actual_pixels_are_clipped_by_lips(self):
        y, x = np.indices((140, 240), dtype=np.float32)
        teeth = [Teeth(np.asarray(layer), j == 1) for j, layer in enumerate(teeth_template("shark", 6).values())]
        sizes = []
        for amount in (.08, .4, .7, 1.):
            frame = np.zeros((140, 240, 3), np.uint8)
            top, bottom = 70-45*amount+y*0, 70+45*amount+y*0
            u = (x-120)/100
            inside = (abs(u)<1) & (y >= top) & (y <= bottom)
            for t in teeth:
                t.draw(frame, u, y, top, bottom, inside, 200., 200., Expression(mouth=amount))
            self.assertFalse(frame[~inside].any())
            sizes.append(np.count_nonzero(frame[..., 0]))
        self.assertEqual(sizes[0], 0)
        self.assertTrue(np.all(np.diff(sizes) > 0))
