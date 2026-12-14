"""Run the seven-class checkpoint selected on the validation set."""
import json
from pathlib import Path

import torch
from PIL import Image

if __package__:
    from .networks import backbone, classification_head, image_batch
    from .taxonomy import LABELS
else:
    from networks import backbone, classification_head, image_batch
    from taxonomy import LABELS


class TrashClassifier:
    def __init__(self):
        folder = Path(__file__).resolve().parent / "model" / "seven_class"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.architecture = json.loads((folder / "selected.json").read_text())["architecture"]
        checkpoint = torch.load(folder / f"{self.architecture}.pt", map_location="cpu",
                                weights_only=True)
        self.labels = checkpoint["labels"]
        if self.labels != list(LABELS) or checkpoint["architecture"] != self.architecture:
            raise ValueError("Checkpoint labels or architecture do not match the deployment")
        local_weights = folder / "backbone.pt"
        self.model, width = backbone(self.architecture, pretrained=not local_weights.exists())
        if local_weights.exists():
            self.model.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
        self.head = classification_head(width, len(self.labels))
        self.head.load_state_dict(checkpoint["head"])
        self.head.to(self.device).eval()
        self.model.to(self.device).eval()

    @staticmethod
    def from_opencv_frame(frame):
        import cv2
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    @torch.inference_mode()
    def predict(self, pil_image):
        x = image_batch(pil_image).to(self.device)
        features = (self.model(x) + self.model(x.flip([-1]))) * .5
        probs = self.head(features).softmax(dim=1)[0]
        score, index = probs.max(dim=0)
        label = self.labels[index.item()]
        return label, score.item(), LABELS[label]
