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


class ResumeTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_training(self):
        from ai_server.train.compare import train

        config = dict(seed=42, batch=7, lr=.003, epochs=4, flip=.5, brightness=.15,
                      shift=4, degrees=15, zoom=.12, smoothing=.03, ema=.98,
                      size=64, pretrained=False, manifest_sha256="sample")
        x = torch.randint(0, 256, (14, 64, 64, 3), generator=torch.Generator().manual_seed(42),
                          dtype=torch.uint8)
        data = x, torch.arange(7).repeat(2)
        cpu = torch.device("cpu")
        for name in NAMES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                train(name, data, data, config, cpu, base)
                saved = base / "checkpoints" / name
                self.assertEqual(sorted(f.name for f in saved.iterdir()), ["epoch_02.pt", "epoch_04.pt"])
                checkpoint = saved / "epoch_02.pt"
                other = base / "resumed"
                with self.assertRaisesRegex(ValueError, "same dataset"):
                    train(name, data, data, dict(config, manifest_sha256="different"), cpu, other, checkpoint)
                train(name, data, data, config, cpu, other, checkpoint)
                final = Path("checkpoints") / name / "epoch_04.pt"
                original = torch.load(base / final, map_location="cpu", weights_only=True)
                resumed = torch.load(other / final, map_location="cpu", weights_only=True)
                self.assertEqual(original["history"], resumed["history"])
                self.assertEqual(original["schedule"], resumed["schedule"])
                self.assertEqual(original["best"]["best_epoch"], resumed["best"]["best_epoch"])
                torch.testing.assert_close(original["best"]["state_dict"], resumed["best"]["state_dict"],
                                           rtol=0, atol=0)
                torch.testing.assert_close(original["optimizer"]["state"], resumed["optimizer"]["state"],
                                           rtol=0, atol=0)
                for key in ("model", "average", "torch_rng"):
                    torch.testing.assert_close(original[key], resumed[key], rtol=0, atol=0)

    def test_six_distinct_views_for_asymmetric_image(self):
        from ai_server.train.collected import variants

        photo = Image.fromarray(np.random.default_rng(42).integers(
            0, 256, (85, 103, 3), dtype=np.uint8))
        views = dict(variants(photo))
        self.assertEqual(len({view.tobytes() for view in views.values()}), 6)
        self.assertTrue(all(view.size == (224, 224) for view in views.values()))

    def test_architectures_are_built_from_basic_layers(self):
        from ai_server.scratch import BasicBlock, InvertedResidual, SqueezeExcitation, build

        self.assertEqual(NAMES, ("resnet18", "mobilenet_v3_small"))
        resnet, mobile = [build(name) for name in NAMES]
        self.assertEqual(sum(isinstance(m, BasicBlock) for m in resnet.modules()), 8)
        blocks = [m for m in mobile.modules() if isinstance(m, InvertedResidual)]
        self.assertEqual(len(blocks), 11)
        self.assertEqual(sum(isinstance(m, SqueezeExcitation) for m in mobile.modules()), 9)
        self.assertTrue(any(isinstance(m, torch.nn.Hardswish) for m in mobile.modules()))
        for block in blocks:
            self.assertTrue(any(isinstance(m, torch.nn.Conv2d) and m.groups == m.in_channels
                                and m.kernel_size in ((3, 3), (5, 5)) for m in block.branch))
        for net in (resnet, mobile):
            self.assertEqual(net.eval()(torch.zeros(1, 3, 64, 64)).shape, (1, len(LABELS)))


class PublishedExperimentTests(unittest.TestCase):
    def test_same_split_twenty_epochs_and_valid_test_totals(self):
        dataset = json.loads((OUT / "dataset.json").read_text())
        self.assertEqual(dataset["commons_originals_by_label"], dict.fromkeys(LABELS, 30))
        self.assertEqual(dataset["commons_train_samples"], 1260)
        counts = dataset["split_by_label"]
        expected = [counts[label]["test"] for label in LABELS]
        self.assertEqual(sum(expected), 1294)
        configs = []
        for name in NAMES:
            report, _ = read_pair(OUT, name, dataset["manifest_sha256"])
            configs.append(report["config"])
            self.assertFalse(report["config"]["pretrained"])
            self.assertEqual([e["epoch"] for e in report["history"]], list(range(1, 21)))
            best = max(report["history"], key=lambda e: e["val"]["macro_f1"])
            self.assertEqual(report["best_epoch"], best["epoch"])
            matrix = np.asarray(report["confusion_matrix"])
            self.assertEqual(matrix.sum(axis=1).tolist(), expected)
            self.assertAlmostEqual(matrix.trace() / matrix.sum(), report["test_accuracy"])
        self.assertEqual(configs[0], configs[1])
