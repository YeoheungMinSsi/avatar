"""다운로드 및 GPU 없이 분할 학습과 원본 좌표 저장을 확인한다."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from . import CLASSES, weights_path
from .contours import polygons, rasterize, reconstruction_iou
from .detect_image import open_source, save_fallback
from .extract import clean_teeth, export_region, mouth_matrix, segment, teeth_template
from .model import Segmenter, load_model
from .synthetic import STYLES, sample
from .train import batches, loss_fn


class SegmentationTests(unittest.TestCase):
    def test_members_and_holes(self):
        mask = np.zeros((40, 40), np.uint8)
        mask[1:16, 2:20] = mask[10:22, 28:32] = 1
        mask[5:10, 6:11] = 0
        curves = polygons(mask)
        self.assertEqual(len(curves), 3)
        self.assertEqual(sum(c["parent"] >= 0 for c in curves), 1)
        np.testing.assert_array_equal(rasterize(curves, mask.shape), mask)
        self.assertEqual(polygons(mask*0), [])

    def test_shark_details(self):
        nine = np.array(teeth_template("shark", 9)["upper_teeth"])[..., 3] > 0
        five = np.array(teeth_template("shark", 5)["upper_teeth"])[..., 3] > 0
        self.assertFalse(np.array_equal(nine, five))
        results = reconstruction_iou([nine, five])
        self.assertGreater(results["adaptive"]["mean_iou"], results["12"]["mean_iou"])
        self.assertGreater(results["adaptive"]["mean_iou"], .97)

    def test_fallback_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(save_fallback(folder, {}, "preserve", 9), {})
            ref = {"parts": {"upper_teeth": {"file": "a.png"}, "lower_teeth": {"file": "b.png"}}}
            seen = {"mouth": {"parts": {"upper_teeth": {}}}}
            extra = save_fallback(folder, seen, "shark", 8, ref)
            self.assertEqual(extra, {"lower_teeth": {"source": "reference", "file": "../reference/b.png"}})
            self.assertFalse(list(folder.iterdir()))
            extra = save_fallback(folder, seen, "shark", 8)
            self.assertEqual(extra["lower_teeth"]["count"], 8)
            self.assertTrue((folder / extra["lower_teeth"]["file"]).exists())
            self.assertNotIn("upper_teeth", extra)

    def test_export_original_coordinates_and_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = Image.new("RGBA", (10, 12), (55, 44, 33, 128))
            source.putpixel((4, 6), (7, 6, 5, 0))
            source.save(folder / "input.png")
            rgb, original = open_source(folder / "input.png")
            self.assertEqual(rgb.getpixel((4, 6)), (114, 114, 114))
            mask = np.full((3, 4), 4, np.uint8)
            result = export_region("mouth", ([3, 5], mask), original, folder)
            part = result["parts"]["upper_teeth"]
            self.assertEqual(part["pixels"], 11)
            self.assertEqual(result["size"], [4, 3])
            self.assertIn([3, 5], part["contours"][0]["xy"])
            with Image.open(folder / part["file"]) as layer:
                self.assertEqual(layer.getpixel((0, 0)), (55, 44, 33, 128))
                self.assertEqual(layer.getpixel((1, 1))[3], 0)

    def test_mouth_guards(self):
        points = np.zeros((12, 2), np.float32)
        self.assertEqual(mouth_matrix(points), (None, False))
        points[::3] = [[0, 10], [20, 9], [40, 10], [20, 11]]
        self.assertFalse(mouth_matrix(points)[1])
        points[9, 1] = 21
        matrix, opened = mouth_matrix(points)
        self.assertTrue(opened)
        np.testing.assert_allclose(matrix @ [64, 64, 1], points[::3].mean(0))
        self.assertFalse(mouth_matrix(points / 4)[1])
        with self.assertRaises(ValueError):
            segment(None, {"points": points}, {})

    def test_remove_dark_teeth_and_false_tongue(self):
        crop = np.full((20, 20, 3), 110, np.uint8)
        labels = np.zeros(crop.shape[:2], np.uint8)
        labels[6:10, 5:15] = 4
        labels[10:12, 5:15] = 3
        clean_teeth(crop, labels)
        self.assertFalse((labels >= 3).any())

    def test_synthetic_batch_and_loss(self):
        rng = np.random.default_rng(17)
        data = np.stack([sample(rng, style) for style in STYLES])
        np.testing.assert_array_equal(data[0], sample(np.random.default_rng(17), "closed"))
        self.assertLessEqual(data[0, ..., 3].max(), 1)
        self.assertTrue(np.isin([4, 5], data[-1, ..., 3]).all())
        x, y = next(batches(data, 2, torch.device("cpu"), rng))
        model = Segmenter("mouth")
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 6, 128, 128))
        loss = loss_fn(logits, y, torch.ones(6))
        loss.backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_weight_versions_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                weights_path("mouth", folder=folder)
            for v in (2, 10):
                (folder / f"character_segmentation_mouth_v{v}.pt").touch()
            self.assertTrue(weights_path("mouth", folder=folder).name.endswith("_v10.pt"))
            self.assertTrue(weights_path("mouth", new=True, folder=folder).name.endswith("_v11.pt"))
            path = weights_path("face", new=True, folder=folder)
            self.assertTrue(path.name.endswith("_v1.pt"))
            torch.save(dict(task="mouth", classes=CLASSES["mouth"]), path)
            with self.assertRaises(ValueError):
                load_model("face", path, "cpu")


if __name__ == "__main__":
    unittest.main()
