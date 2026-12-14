"""다운로드, 실제 가중치와 카메라 없이 합성 데이터부터 렌더링까지 확인한다."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import SCHEMA, SIZE, weights_path
from .geometry import U
from .model import build, guide_points, ink_inputs, load_model
from .prepare_dataset import prepare
from .runtime import Adjustment, Runtime, load_runtime
from .train import Split, evaluate, ink_loss

if "." in __package__:
    from ..avatar_live.motion import Expression
    from ..avatar_live.render import Avatar
    from ..avatar_live.test_mesh import dense_fixture
else:
    from avatar_live.motion import Expression
    from avatar_live.render import Avatar
    from avatar_live.test_mesh import dense_fixture


CPU = torch.device("cpu")


class PairsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)/"pairs"
        prepare(cls.root, 10)

    def test_split_and_identity(self):
        seen = set()
        for name in ("train", "valid", "test"):
            path = self.root/name
            with np.load(path/"pairs.npz") as data:
                identities = set(data["identity"].tolist())
                self.assertTrue(seen.isdisjoint(identities))
                seen.update(identities)
                self.assertEqual(data["controls"].shape, (24*len(identities), 27))
                self.assertTrue((data["target"][:, 0] <= data["target"][:, 1]).all())
                self.assertGreater(data["width_ratio"].min(), 0.)
                neutral = data["pose"] == "neutral"
            np.testing.assert_array_equal(np.load(path/"neutral.npy"), np.load(path/"target.npy")[neutral])
            masks = np.load(path/"ink.npy")
            self.assertTrue(masks.any(axis=(-2, -1)).all())
            self.assertFalse(masks[..., [0, -1], :].any())
        self.assertEqual(len(seen), 10)
        with self.assertRaises(FileExistsError):
            prepare(self.root, 10)

    def test_model_shapes_and_active_metrics(self):
        coords = Split(self.root, "valid", CPU)
        net = build("mlp")
        x = coords.features
        pred = net(x)
        self.assertTrue((pred[:, 0] <= pred[:, 1]).all())
        torch.testing.assert_close(pred[~coords.active], guide_points(x)[~coords.active])
        strokes = Split(self.root, "valid", CPU, net)
        actual = evaluate(strokes, None)
        self.assertEqual(actual["eye"]["patches"], 32)
        self.assertEqual(actual["mouth"]["patches"], 19)
        inputs, target, _, _ = next(strokes.batches(3))
        self.assertEqual(inputs.shape, (3, 6, SIZE, SIZE))
        for name in ("ink", "student"):
            model = build(name)
            loss = ink_loss(model(inputs), target)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertLess(ink_loss(target, target), ink_loss(torch.zeros_like(target), target))

    def test_stroke_width_changes_mask(self):
        x = Split(self.root, "test", CPU).features[:1].expand(2, -1)
        mask = ink_inputs(guide_points(x), x[:, -1], torch.tensor([.015, .035]))[:, -1]
        self.assertLess(mask[0].sum(), mask[1].sum())


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save(self, kind, version, parent=None, iou=80):
        path = self.root/f"{kind}_v{version}.pt"
        torch.save(dict(schema=SCHEMA, task=kind, state=build(kind).state_dict(),
                        valid={p: dict(iou_pct=iou) for p in ("eye", "mouth")},
                        source=dict(mlp=parent)), path)
        return path

    def test_version_compatibility_and_fallback(self):
        self.assertIsNone(load_runtime("auto", CPU, self.root))
        self.assertIsNone(load_runtime("off", CPU, self.root))
        with self.assertRaises(FileNotFoundError):
            load_runtime("mlp", CPU, self.root)
        self.save("mlp", 9)
        latest = self.save("mlp", 10)
        self.assertEqual(weights_path("mlp", folder=self.root), latest)
        self.assertEqual(weights_path("mlp", folder=self.root, new=True).name, "mlp_v11.pt")
        self.save("student", 1, "mlp_v9.pt")
        self.assertIsNone(load_runtime("auto", CPU, self.root).ink)
        with self.assertRaises(ValueError):
            load_runtime("student", CPU, self.root)
        bad = self.save("ink", 1, latest.name, 0)
        with self.assertRaises(ValueError):
            load_model(bad, CPU)
        self.save("polish", 1, latest.name)
        self.assertTrue(hasattr(load_runtime("auto", CPU, self.root).ink, "enc"))
        self.save("student", 2, latest.name)
        self.assertIsInstance(load_runtime("auto", CPU, self.root).ink, torch.nn.Sequential)

    def test_closed_and_crossed_contours(self):
        q = np.stack([np.full_like(U, .05), np.full_like(U, -.05)])
        change = Adjustment(q, None, 1.)
        top, bottom = change.curves(U, U*0, np.abs(U), 30.)
        self.assertTrue((top <= bottom).all())
        self.assertEqual(top[8], bottom[8])
        np.testing.assert_array_equal(bottom[[0, -1]], [1., 1.])
        top, bottom = Adjustment(-q, None, 1.).curves(U, U, U, 30.)
        np.testing.assert_array_equal(top, bottom)

    def test_neutral_return_and_missing_region(self):
        avatar = Avatar(dense_fixture(self.root), 256)
        baseline = avatar.render(Expression())
        runtime = Runtime(CPU, build("mlp"), build("student"))
        avatar.expression_model = runtime
        self.assertEqual(runtime.predict(avatar, Expression()), [None]*3)
        request = Expression(blink_l=.7, mouth=.65, pucker=.6)
        left, right, mouth = runtime.predict(avatar, request)
        self.assertIsNotNone(left)
        self.assertIsNone(right)
        self.assertIsNotNone(mouth)
        result = avatar.render(request)
        self.assertFalse(np.array_equal(result, baseline))
        np.testing.assert_array_equal(result, avatar.render(request))
        np.testing.assert_array_equal(baseline, avatar.render(Expression()))
        avatar.eyes[0], avatar.mouth = None, None
        self.assertEqual(runtime.predict(avatar, request), [None]*3)


if __name__ == "__main__":
    unittest.main()
