"""다운로드나 GPU 없이 실행하는 캐릭터 랜드마크 회귀 테스트."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch

from . import ANCHORS, ANCHORS58, COMMON58, COUNT, MIRROR, MIRROR58, NOSE, as58, weights_path
from .dense import INTERPOLATION, expand, pupil_center
from .dense98 import INTERPOLATION98, expand98
from .fangs import mouth_details
from .detect_image import crop_square, nose_enabled, predict_faces, project
from .model import create_model, create_landmark_model, errors
from .prepare_dataset import Faces, prepare, upgrade_index
from .train import augment_geometry, run_epoch


class LandmarkTests(unittest.TestCase):
    def test_pose_controls_rendering_only(self):
        for yaw, pitch in [(0, 0), (9.9, -9.9)]:
            self.assertFalse(nose_enabled(yaw, pitch))
        for yaw, pitch in [(10, 0), (-10, 0), (0, 10), (0, -10)]:
            self.assertTrue(nose_enabled(yaw, pitch))
        self.assertFalse(nose_enabled(20, 0, "hide"))
        self.assertTrue(nose_enabled(0, 0, "show"))
        with self.assertRaises(ValueError):
            nose_enabled(float("nan"))

    def test_projection_and_padding(self):
        image = Image.new("RGB", (200, 100), "red")
        crop, transform = crop_square(image, [0, 0, 80, 60])
        self.assertEqual(crop.getpixel((0, 0)), (114, 114, 114))
        points = np.full((COUNT, 2), 0.5)
        points[0] = 0
        out = project(points, transform, image.size, False)
        self.assertEqual(out["points"][NOSE], [40, 30])
        self.assertFalse(out["active"][0])
        self.assertFalse(out["active"][NOSE])
        with self.assertRaises(ValueError):
            crop_square(image, [20, 25, 15, 30])

    def test_mirror_order(self):
        self.assertEqual([MIRROR[i] for i in MIRROR], list(range(COUNT)))
        self.assertEqual([MIRROR58[i] for i in [8, 27, 33, 43, 45, 46]], [8, 37, 39, 44, 45, 52])
        np.testing.assert_array_equal(np.array(MIRROR)[COMMON58], np.array(COMMON58)[MIRROR58])
        np.testing.assert_allclose(INTERPOLATION98[MIRROR], INTERPOLATION98[:, MIRROR58], atol=1e-6)
        old = [4, 3, 2, 1, 0, 10, 9, 8, 7, 6, 5, 19, 18, 17, 22, 21, 20,
               13, 12, 11, 16, 15, 14, 23, 26, 25, 24, 27]
        np.testing.assert_allclose(INTERPOLATION[MIRROR58], INTERPOLATION[:, old], atol=1e-6)
        xy = torch.linspace(.2, .8, COUNT).view(1, COUNT, 1).expand(1, COUNT, 2)
        params = torch.tensor([[.5, .1, .17/.31, .5, .5]])
        with patch.object(torch, "rand", return_value=params):
            _, actual = augment_geometry(torch.zeros(1, 3, 16, 16), xy, flip_order=MIRROR)
        expected = xy[:, MIRROR].clone()
        expected[:, :, 0] = 1 - expected[:, :, 0]
        torch.testing.assert_close(actual, expected)

    def test_error_normalization(self):
        points = torch.zeros(1, COUNT, 2)
        points[:, ANCHORS[19], 0] = 0.5
        delta = torch.tensor([.03, .04])
        torch.testing.assert_close(errors(points + delta, points), torch.full((1, COUNT), 10.))

    def test_dense_preserves_anchors_and_tracks_dark_region(self):
        rng = np.random.default_rng(42)
        original = rng.random((28, 2), dtype=np.float32)
        points = expand(np.zeros((64, 64, 3), np.uint8), original)
        self.assertEqual(points.shape, (58, 2))
        np.testing.assert_array_equal(points[ANCHORS58], original)
        dense = expand98(np.zeros((64, 64, 3), np.uint8), points)
        self.assertEqual(dense.shape, (98, 2))
        np.testing.assert_array_equal(as58(dense), points)
        np.testing.assert_array_equal(dense[ANCHORS], original)
        self.assertTrue(((dense >= 0) & (dense <= 1)).all())
        self.assertTrue(((points >= 0) & (points <= 1)).all())
        eye = np.array([[10, 10], [20, 8], [30, 10], [32, 16],
                        [30, 22], [20, 24], [10, 22], [8, 16]], np.float32)
        gray = np.full((40, 40), 245, np.uint8)
        gray[11:20, 13:17] = 5
        self.assertLess(pupil_center(gray, eye)[0], 19)

    def test_load_old_and_upgrade(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "v1.pt"
            model = create_landmark_model(num_landmarks=28)
            torch.save(model.state_dict(), path)
            self.assertEqual(create_model(path).num_landmarks, 28)
            upgraded = create_model(path, upgrade=True)
            self.assertEqual(upgraded.num_landmarks, 98)
            torch.testing.assert_close(upgraded.head[2].weight[ANCHORS], model.head[2].weight)
            v2 = create_landmark_model(num_landmarks=58)
            torch.save(v2.state_dict(), path)
            self.assertEqual(create_model(path).num_landmarks, 58)
            upgraded = create_model(path, upgrade=True)
            torch.testing.assert_close(upgraded.head[2].weight[COMMON58], v2.head[2].weight)
            active = project(np.full((28, 2), .5), (0, 0, 20), (20, 20), False)["active"]
            self.assertFalse(active[23])

    def test_active_points(self):
        p = np.full((98, 2), .5)
        active = project(p, (0, 0, 64), (64, 64), False)["active"]
        self.assertFalse(any(active[63:78] + active[90:]))
        p[41, 1] -= .15
        p[81, 1] -= .1
        active = project(p, (0, 0, 64), (64, 64), True)["active"]
        self.assertTrue(all(active[63:68] + active[73:78] + active[90:]))
        self.assertFalse(any(active[68:73]))

    def test_fangs_are_optional_and_outside_landmark_count(self):
        image = Image.new("RGB", (192, 160), "#813838")
        mouth = np.zeros((12, 2), np.float32)
        mouth[::3] = [[32, 80], [96, 63], [160, 80], [96, 104]]
        self.assertEqual(mouth_details(image, mouth), (None, []))
        draw = ImageDraw.Draw(image)
        draw.polygon([(40, 60), (152, 60), (140, 88), (130, 70), (60, 70), (50, 88)], fill="white")
        self.assertEqual([item["side"] for item in mouth_details(image, mouth)[1]], ["left", "right"])
        mouth[9] = mouth[3]
        self.assertEqual(mouth_details(image, mouth), (None, []))

    def test_clear_mouth_outline(self):
        image = Image.new("RGB", (192, 160), "#ffeada")
        ImageDraw.Draw(image).ellipse((28, 56, 164, 104), fill="#802d28")
        mouth = np.zeros((12, 2), np.float32)
        mouth[::3] = [[32, 80], [96, 63], [160, 80], [96, 97]]
        outline, tips = mouth_details(image, mouth)
        self.assertEqual(len(outline), 12)
        self.assertEqual(tips, [])
        np.testing.assert_allclose(np.asarray(outline)[::3],
                                   [[28, 80], [96, 56], [164, 80], [96, 104]], atol=1)

    def test_empty_and_multi(self):
        image = Image.new("RGB", (280, 160))
        model = create_model().eval()
        self.assertEqual(predict_faces(model, image, []), [])
        boxes = [{"box": [30, 30, 120, 120]}, {"box": [150, 30, 240, 120]}]
        found = predict_faces(model, image, boxes, pitch=-10)
        self.assertEqual(len(found), 2)
        self.assertEqual(len(found[0]["points"]), COUNT)
        self.assertTrue(found[1]["active"][NOSE])
        self.assertAlmostEqual(found[1]["points"][0][0] - found[0]["points"][0][0], 120, places=2)

    def test_numeric_versions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(weights_path(True, root).name, "character_landmark_v1.pt")
            for v in ("9", "10", "10_copy"):
                (root / f"character_landmark_v{v}.pt").touch()
            self.assertEqual(weights_path(folder=root).name, "character_landmark_v10.pt")

    def test_filter_split_and_cpu_step(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with zipfile.ZipFile(root / "data.zip", "w") as archive:
                for i in range(14):
                    buffer = io.BytesIO()
                    Image.new("RGB", (64, 64), (min(i, 12), 0, 0)).save(buffer, format="PNG")
                    archive.writestr(f"data/{i:02}.png", buffer.getvalue())
                    archive.writestr(f"data/data/{i:02}.png", buffer.getvalue())
            xy = np.zeros((14, 28, 2), dtype=np.float32)
            xy[:, 11, 0] = -.5
            xy[:, 19, 0] = .5
            xy[1, 5, :] = np.nan
            np.savez(root / "landmarks.npz", landmarks=xy, keep=np.arange(14) != 0)
            prepare(root)
            upgrade_index(root)
            with np.load(root/"index.npz") as index:
                np.testing.assert_array_equal(index["points98"][:, COMMON58], index["points58"])
            data = [Faces(root, split) for split in ("train", "valid", "test")]
            colors = [int(d.rgb[row, 0, 0, 0]) for d in data for row in d.rows]
            self.assertEqual(sorted(colors), list(range(2, 13)))
            model = create_model()
            opt = torch.optim.AdamW(model.parameters())
            loss, nme = run_epoch(model, [next(data[0].batches(2))], torch.device("cpu"), opt,
                                  torch.amp.GradScaler("cuda", enabled=False))
            self.assertTrue(np.isfinite([loss, nme]).all())
            del data


if __name__ == "__main__":
    unittest.main()
