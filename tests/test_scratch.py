import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ai_server.model import TrashClassifier
from ai_server.scratch import NAMES, OUT, combine_views, image_batch, normalize, resize, view_logits
from ai_server.taxonomy import LABELS
from ai_server.train.report import calibrate, choose_policy, read_pair
from ai_server.train.compare import update_average
from ai_server.train.samples import augment, balanced_indices


class TrainingTests(unittest.TestCase):
    def test_load_predict_cpu(self):
        image = Image.new("RGBA", (87, 65), (25, 75, 130, 200))
        cached = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        torch.testing.assert_close(image_batch(image), normalize(torch.from_numpy(resize(cached))[None]))
        for name in NAMES:
            net = TrashClassifier(name, device="cpu")
            self.assertFalse(net.model.training)
            label, score, title = net.predict(image)
            self.assertEqual(title, LABELS[label])
            self.assertTrue(0 <= score <= 1)

    def test_balancing_is_seeded(self):
        y = torch.tensor(list(range(7)) + [6] * 28)
        ids = balanced_indices(y, np.random.default_rng(42))
        self.assertEqual(y[ids].bincount().tolist(), [5] * 7)
        self.assertTrue(torch.equal(ids, balanced_indices(y, np.random.default_rng(42))))

    def test_mixed_manifest_or_replaced_weights_are_rejected(self):
        name = NAMES[0]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for suffix in (".pt", ".json"):
                shutil.copy(OUT / (name + suffix), folder)
            with self.assertRaisesRegex(ValueError, "manifest"):
                read_pair(folder, name, "wrong-dataset")
            (folder / (name + ".pt")).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "hash"):
                read_pair(folder, name, json.loads((OUT / "dataset.json").read_text())["manifest_sha256"])

    def test_calibration_requires_precision_and_support(self):
        y = torch.ones(40, dtype=torch.long)
        probs = torch.tensor([[.05, .95]] * len(y))
        self.assertEqual(calibrate(y, probs)["threshold"], .60)
        y[:10] = 0
        self.assertIsNone(calibrate(y, probs)["threshold"])
        self.assertIsNone(calibrate(y[1:15], probs[1:15])["threshold"])

    def test_augmentation_is_seeded_and_can_be_disabled(self):
        batch = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
        unchanged = augment(batch, np.random.default_rng(42), 0, 0, 0, 0, 0)
        torch.testing.assert_close(unchanged, batch)
        a = augment(batch, np.random.default_rng(42), .5, .15, 4)
        b = augment(batch, np.random.default_rng(42), .5, .15, 4)
        self.assertEqual(a.shape, batch.shape)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(batch, a))
        self.assertLessEqual(a.abs().max().item(), 1.)

    def test_ema_updates_batchnorm_buffers_and_parameters(self):
        current = torch.nn.BatchNorm2d(2)
        average = torch.nn.BatchNorm2d(2)
        with torch.no_grad():
            current.weight.fill_(3.)
            current.running_mean.fill_(4.)
            current.num_batches_tracked.fill_(7)
        update_average(average, current, .75)
        torch.testing.assert_close(average.weight, torch.full((2,), 1.5))
        torch.testing.assert_close(average.running_mean, torch.ones(2))
        self.assertEqual(average.num_batches_tracked.item(), 7)
        update_average(average, current, 0.)
        torch.testing.assert_close(average.state_dict(), current.state_dict())

    def test_view_positions_are_independent_of_batching(self):
        net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                  torch.nn.Linear(3, len(LABELS)))
        x = torch.randn(3, 3, 64, 64)
        views = view_logits(net, x, 6)
        self.assertEqual(views.shape, (6, len(x), len(LABELS)))
        torch.testing.assert_close(views[0], net(x))
        torch.testing.assert_close(views[1], net(x.flip(-1)))
        for count in (1, 2, 6):
            policy = {"views": count, "bias": [0.] * len(LABELS)}
            single = view_logits(net, x[1:2], count)
            torch.testing.assert_close(combine_views(views, policy)[1], combine_views(single, policy)[0])
        with self.assertRaises(ValueError):
            view_logits(net, x, 3)

    def test_policy_uses_train_counts_and_validation_only(self):
        truth = torch.arange(7)
        logits = torch.eye(7).repeat(6, 1, 1)
        logits[0, 0, 1] = 1.25
        best, candidates = choose_policy(logits, truth, [20] * 7)
        self.assertEqual(best["accuracy"], 1.)
        self.assertEqual(best["policy"]["views"], 2)
        self.assertEqual(best["policy"]["prior_strength"], 0)
        self.assertGreaterEqual(best["macro_f1"], candidates[0]["macro_f1"])
        self.assertEqual(len(candidates), 9)
        self.assertEqual(candidates[0]["accuracy"], 6 / 7)
