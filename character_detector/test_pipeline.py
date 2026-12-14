"""데이터 다운로드나 학습 없이 실행하는 좌표 변환 및 손실 회귀 테스트."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import detect_image, test_model, train
from .detect_image import decode, detect_faces, merge_scales, predict_batch
from .prepare_dataset import (GRID_SIZE, INPUT_SIZE, TRAIN_SIZE, grid_targets, scale_jitter,
                              pyramid_targets, CharacterFaces, augment_style, add_noise)
from .pyramid import PyramidDetector
from .test_model import match
from .train import detection_loss


def fake_grid(boxes):
    grid = grid_targets(boxes)
    grid[0] = grid[0] * 20 - 10
    return grid


class DetectorTests(unittest.TestCase):
    def test_training_augmentation_options(self):
        parser = train.build_parser()
        cases = [
            ([], (True, True, True, 0.2)),
            (["--no-style-augment"], (True, False, True, 0.2)),
            (["--no-scale-augment"], (True, True, False, 0.2)),
            (["--mosaic", "0"], (True, True, True, 0.0)),
            (["--style-augment", "--scale-augment", "--mosaic", "0.4"], (True, True, True, 0.4)),
            (["--no-augment", "--style-augment", "--mosaic", "1"], (False, False, False, 0.0)),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                args = train.parse_args(parser, flags)
                self.assertEqual((args.augment, args.style_augment, args.scale_augment, args.mosaic), expected)

    def test_training_weight_selection(self):
        with TemporaryDirectory() as folder, patch.object(train, "WEIGHTS_DIR", Path(folder)):
            base, source = train.initialize_model()
            self.assertIsNone(source)
            self.assertEqual(train.weights_path(new=True).name, "character_detector_v1.pt")
            older = Path(folder) / "character_detector_v9.pt"
            latest = Path(folder) / "character_detector_v10.pt"
            train.save_weights(base, older)
            train.save_weights(PyramidDetector(base), latest)
            model, source = train.initialize_model()
            self.assertEqual(source, latest)
            self.assertIsInstance(model, PyramidDetector)
            self.assertFalse(next(model.base.s1.parameters()).requires_grad)
            self.assertEqual(train.weights_path(new=True).name, "character_detector_v11.pt")
            model, source = train.initialize_model(older)
            self.assertEqual(source, older)
            self.assertNotIsInstance(model, PyramidDetector)
            with patch.object(torch, "load", side_effect=AssertionError):
                model, source = train.initialize_model(scratch=True, pyramid=True)
            self.assertIsNone(source)
            self.assertTrue(next(model.base.s1.parameters()).requires_grad)
            with self.assertRaises(FileNotFoundError):
                train.initialize_model(Path(folder) / "missing.pt")

    def test_style_augmentation_preserves_source(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        image[:, 10:, 0] = 220
        image.flags.writeable = False
        for style in (0.05, 0.2):
            with patch("random.random", side_effect=[style, 1, 1, 1]):
                pixels = augment_style(image)
            self.assertEqual(pixels.shape, image.shape)
            self.assertEqual(pixels.dtype, np.uint8)
            np.testing.assert_array_equal(pixels[..., 0], pixels[..., 2])
            self.assertGreater(np.ptp(pixels), 0)
        self.assertEqual(image[0, 20, 0], 220)

    def test_noise_matches_reference_and_handles_partial_block(self):
        for height in (7, 35, TRAIN_SIZE):
            pixels = np.empty((height, TRAIN_SIZE, 3), dtype=np.uint8)
            pixels[:] = [0, 128, 255]
            pixels.flags.writeable = False
            rng = np.random.default_rng(42)
            noise = rng.standard_normal((height, TRAIN_SIZE, 1), dtype=np.float32) * 5
            expected = np.clip(pixels + noise, 0, 255).astype(np.uint8)
            actual = add_noise(pixels, np.random.default_rng(42))
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, np.uint8)
            self.assertFalse(np.shares_memory(actual, pixels))

    def test_only_empty_images_retry_and_stop_at_success(self):
        images = [Image.new("RGB", (100, 100), "red"), Image.new("RGB", (40, 50), "blue")]
        found = (np.array([[1, 2, 10, 12]]), np.array([0.7]))
        empty = (np.empty((0, 4)), np.empty(0))
        with patch.object(detect_image, "collect_candidates",
                          side_effect=[[found, empty], [empty], [found]]) as collect:
            results = predict_batch(None, images)
        self.assertEqual([len(r[0]) for r in results], [1, 1])
        self.assertEqual(collect.call_args_list[1].args[1], images[1:])
        self.assertEqual(collect.call_args_list[1].args[2], (896,))
        adjusted = collect.call_args_list[2].args[1][0]
        self.assertEqual(adjusted.size, images[1].size)
        self.assertEqual(len(set(adjusted.getpixel((0, 0)))), 1)
        with patch.object(detect_image, "collect_candidates", side_effect=[[empty], [found]]) as collect:
            self.assertEqual(len(detect_faces(None, images[0])), 1)
            self.assertEqual(collect.call_count, 2)

    def test_retry_floor_and_explicit_threshold(self):
        image = Image.new("RGB", (40, 50))
        low = (np.array([[0, 0, 20, 20], [22, 22, 35, 35]]), np.array([0.48, 0.41]))
        with patch.object(detect_image, "collect_candidates", return_value=[low]) as collect:
            self.assertEqual(detect_faces(None, image), [{"box": [0, 0, 20, 20], "score": 0.48}])
            self.assertEqual(detect_faces(None, image, threshold=0.5), [])
            self.assertEqual(detect_faces(None, image, retry=False), [])
            self.assertEqual(detect_faces(None, image, fast=True), [])
            self.assertEqual(collect.call_count, 8)
        with patch.object(detect_image, "collect_candidates", return_value=[(np.empty((0, 4)), np.empty(0))]):
            self.assertEqual(detect_faces(None, image), [])

    def test_evaluation_counts_low_score_retry_only_in_auto_mode(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.png"
            Image.new("RGB", (40, 50)).save(path)
            dataset = CharacterFaces.__new__(CharacterFaces)
            dataset.items = [(path, [[1, 2, 10, 12]])]
            low = (np.array([[1, 2, 11, 14]]), np.array([0.48]))
            with patch.object(detect_image, "collect_candidates", return_value=[low]), patch("builtins.print"):
                auto = test_model.evaluate(None, dataset, 1)[0]
                strict = test_model.evaluate(None, dataset, 1, [0.55])[0]
            self.assertEqual((auto["tp"], auto["missed_images"]), (1, 0))
            self.assertEqual((strict["tp"], strict["missed_images"]), (0, 1))

    def test_size_assignment_and_gradient(self):
        torch.manual_seed(1)
        boxes = np.array([[0.2, 0.3, 0.02, 0.02], [0.4, 0.4, 0.10, 0.1],
                          [0.7, 0.7, 0.3, 0.3]], dtype=np.float32)
        levels = pyramid_targets(boxes, TRAIN_SIZE)
        for target, expected in zip(levels, boxes):
            self.assertTrue(target[0].any())
            np.testing.assert_allclose(target[3][target[0].bool()].numpy(), expected[2])
        model = PyramidDetector()
        preds = model(torch.rand(1, 3, TRAIN_SIZE, TRAIN_SIZE))
        self.assertEqual([tuple(p.shape) for p in preds], [(1, 5, n, n) for n in (96, 48, 24)])
        loss = detection_loss(preds, [t[None] for t in levels])
        loss.backward()
        for head in (model.base.cls_head, *model.extra_cls, model.base.box_head, *model.extra_box):
            grad = head[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_mosaic_coordinates(self):
        dataset = CharacterFaces.__new__(CharacterFaces)
        dataset.items = [None] * 4
        dataset.side = TRAIN_SIZE
        def sample(index):
            return torch.zeros(3, TRAIN_SIZE, TRAIN_SIZE, dtype=torch.uint8), np.array([[0.5, 0.5, 0.2, 0.2]])
        with patch.object(dataset, "sample", sample):
            image, boxes = dataset.mosaic_sample(0)
        self.assertEqual(image.shape, (3, TRAIN_SIZE, TRAIN_SIZE))
        np.testing.assert_allclose(boxes[:, :2], [[.25, .25], [.75, .25], [.25, .75], [.75, .75]])
        np.testing.assert_allclose(boxes[:, 2:], .1)

    def test_merge(self):
        a = (np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), np.array([0.9, 0.7]))
        b = (np.array([[1, 0, 11, 10]]), np.array([0.9]))
        boxes, scores = merge_scales([a, b])
        np.testing.assert_allclose(boxes, [[0.5, 0, 10.5, 10], [50, 50, 60, 60]])
        np.testing.assert_allclose(scores, [0.9, 0.595])
        empty, scores = merge_scales([(np.empty((0, 4)), np.empty(0))])
        self.assertEqual(empty.shape, (0, 4))
        self.assertEqual(len(scores), 0)

    def test_scale_jitter(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        with patch("random.randint", side_effect=[384, 64, 64]):
            _, boxes = scale_jitter(image, np.array([[0.5, 0.5, 0.2, 0.2], [0.02, 0.02, 0.01, 0.01]]))
        np.testing.assert_allclose(boxes, [[0.5, 0.5, 0.3, 0.3]])

    def test_multiple_faces_and_nms(self):
        grid = fake_grid([(0.25, 0.5, 0.2, 0.3), (0.75, 0.5, 0.2, 0.3)])
        self.assertGreater(int((grid[0] > 0).sum()), 2)
        boxes, scores = decode(grid)
        self.assertEqual(len(scores), 2)
        np.testing.assert_allclose(boxes[boxes[:, 0].argsort()],
                                   [[0.15, 0.35, 0.35, 0.65], [0.65, 0.35, 0.85, 0.65]], atol=1e-6)

    def test_empty_image_and_loss(self):
        self.assertEqual(len(decode(fake_grid([]))[0]), 0)
        pred = torch.zeros((2, 5, GRID_SIZE, GRID_SIZE), requires_grad=True)
        targets = torch.stack([grid_targets([]), grid_targets([(0.9, 0.2, 0.1, 0.2)])])
        loss = detection_loss(pred, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_one_match_per_label(self):
        boxes = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        self.assertEqual(match(boxes, boxes[:1]).tolist(), [True, False])

    def test_letterbox_inverse(self):
        class FixedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                side = x.shape[-1]
                g = side * GRID_SIZE // INPUT_SIZE
                grid = torch.zeros((1, 5, g, g))
                grid[:, 0] = -10
                grid[:, 0, g//2, g//2] = 10
                grid[:, 3:, g//2, g//2] = 0.25 * side / INPUT_SIZE
                return grid

        model = FixedModel()
        for size, expected in [((800, 400), [300, 100, 500, 300]),
                               ((400, 800), [100, 300, 300, 500])]:
            for fast in (False, True):
                self.assertEqual(detect_faces(model, Image.new("RGB", size), fast=fast)[0]["box"], expected)
