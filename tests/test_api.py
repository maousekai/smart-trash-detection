"""Run against the real FastAPI app and local weights, without a network or devices."""
import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from ai_server import app as server


def png():
    data = io.BytesIO()
    Image.new("RGBA", (120, 80), (33, 66, 99, 200)).save(data, "PNG")
    return data.getvalue()


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    def post(self, content):
        return self.client.post("/predict", files={"image": ("photo.png", content, "image/png")})

    def test_bad_images(self):
        self.assertEqual(self.post(b"not an image").status_code, 400)
        self.assertEqual(self.post(b"x" * (12 * 1024 * 1024 + 1)).status_code, 413)
        with patch.object(server.Image, "open") as op:
            source = op.return_value.__enter__.return_value
            source.width, source.height = 6000, 5001
            self.assertEqual(self.post(png()).status_code, 413)

    def test_preview_runs_both_without_saving(self):
        response = self.post(png())
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual({m["architecture"] for m in data["models"]}, {"mini_vgg", "shufflenet_v2_x0_5"})
        self.assertEqual(data["prediction"], data["models"][0]["prediction"])
        self.assertNotIn("servo_id", data)
        self.assertNotIn("image_url", data)

    def test_uncertainty_preserves_labels_and_scores(self):
        with patch.object(server.classifier, "predict", return_value=("paper", .35, "Giấy")), \
             patch.object(server.second, "predict", return_value=("glass", .90, "Thủy tinh")):
            data = self.post(png()).json()
        self.assertEqual(data["prediction"], "paper")
        self.assertEqual(data["confidence"], .35)
        self.assertTrue(data["low_confidence"])
        self.assertFalse(data["agreement"])

    def test_web_and_reports(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        data = self.client.get("/api/comparison").json()
        self.assertEqual(len(data["models"]), 2)
        self.assertGreater(data["samples"], 0)
        self.assertEqual(self.client.get("/reports/confusion.png").status_code, 200)
        self.assertEqual(self.client.get("/reports/mini_vgg.pt").status_code, 404)
        self.assertEqual(self.client.get("/api/device-config").status_code, 404)
