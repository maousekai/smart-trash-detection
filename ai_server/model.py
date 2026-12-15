"""Load a complete local checkpoint and classify one PIL image, entirely offline."""
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

if __package__:
    from .scratch import NAMES, OUT, SIZE, build, combine_views, image_batch, view_logits
    from .taxonomy import LABELS
else:
    from scratch import NAMES, OUT, SIZE, build, combine_views, image_batch, view_logits
    from taxonomy import LABELS


class TrashClassifier:
    def __init__(self, architecture=None, *, device=None, folder=OUT):
        folder = Path(folder)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
        self.architecture = architecture or selected["architecture"]
        if self.architecture not in NAMES:
            raise ValueError("Unsupported model")
        path = folder / f"{self.architecture}.pt"
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if selected["architecture"] == self.architecture and any(
                report[key] != selected[key] for key in selected):
            raise ValueError("Selected model metadata is stale. Run compare --select.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
            raise ValueError("Invalid checkpoint hash")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.labels = list(LABELS)
        if (checkpoint["labels"] != self.labels or checkpoint["architecture"] != self.architecture
                or checkpoint["manifest_sha256"] != selected["manifest_sha256"]
                or checkpoint["config"]["size"] != SIZE or checkpoint["config"]["pretrained"] is not False
                or any(checkpoint[k] != report[k] for k in (
                    "labels", "architecture", "manifest_sha256", "config", "best_epoch", "validation_macro_f1"))):
            raise ValueError("Incompatible labels, architecture or training metadata")
        self.policy = report.get("inference", {"views": 1, "bias": [0.] * len(LABELS)})
        if self.policy["views"] not in (1, 2, 6) or len(self.policy["bias"]) != len(LABELS):
            raise ValueError("Invalid inference policy")
        self.threshold = report["calibration"]["threshold"]
        self.model = build(self.architecture)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    @staticmethod
    def from_opencv_frame(frame):
        import cv2
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    @torch.inference_mode()
    def predict(self, pil_image):
        batch = image_batch(pil_image).to(self.device)
        logits = view_logits(self.model, batch, self.policy["views"])
        scores = combine_views(logits, self.policy)[0]
        score, index = scores.max(dim=0)
        label = self.labels[index.item()]
        return label, score.item(), LABELS[label]
