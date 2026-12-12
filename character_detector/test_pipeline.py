"""데이터 다운로드나 학습 없이 실행하는 좌표 변환 및 손실 회귀 테스트."""

import unittest

import numpy as np
from PIL import Image
import torch

from .detect_image import decode, detect_faces, merge_scales
from .prepare_dataset import GRID_SIZE, INPUT_SIZE, grid_targets, scale_jitter
from .test_model import match
from .train import detection_loss


def fake_grid(boxes):
    grid = grid_targets(boxes)
    grid[0] = grid[0] * 20 - 10
    return grid


class DetectorTests(unittest.TestCase):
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
        from unittest.mock import patch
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
