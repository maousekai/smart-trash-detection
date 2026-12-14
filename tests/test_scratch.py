import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ai_server.model import TrashClassifier
from ai_server.scratch import NAMES, OUT, image_batch, normalize, resize
from ai_server.taxonomy import LABELS
from ai_server.train.report import calibrate, read_pair
from ai_server.train.samples import balanced_indices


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
