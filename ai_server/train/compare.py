"""Train and compare seven-class transfer-learning heads on a shared manifest."""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ai_server.networks import ARCHITECTURES, backbone, classification_head, normalize
from ai_server.taxonomy import LABELS
from ai_server.train.prepare import DATA, ROOT, SEED

OUT = ROOT / "ai_server" / "model" / "seven_class"


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        digest = self.rows[index]["sha256"]
        return np.load(DATA / "images" / f"{digest}.npy", allow_pickle=False)


@torch.no_grad()
def extract(model, rows, device):
    features = []
    loader = DataLoader(Images(rows), batch_size=48, shuffle=False)
    for batch in loader:
        x = normalize(batch.to(device))
        # Both views belong to the same sample and share the same split.
        features.append((model(x) + model(x.flip([-1]))).mul_(.5).cpu())
    return torch.cat(features).to(device)


def train(name, rows, device, epochs):
    torch.manual_seed(SEED)
    extractor, width = backbone(name, pretrained=True)
    extractor.to(device)
    print(f"Extracting {name} features for {len(rows)} images on {device}", flush=True)
    features = extract(extractor, rows, device)
    labels = list(LABELS)
    targets = torch.tensor([labels.index(r["label"]) for r in rows], device=device)
    split = {s: torch.tensor([i for i,r in enumerate(rows) if r["split"] == s], device=device)
             for s in ("train", "val", "test")}
    net = classification_head(width, len(labels)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0005)
    weights = targets[split["train"]].bincount().float().rsqrt()
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_score = -1
    for epoch in range(1, epochs + 1):
        net.train()
        train_indices = split["train"]
        order = train_indices[torch.randperm(len(train_indices), device=device)]
        for indices in order.split(128):
            optimizer.zero_grad()
            loss = criterion(net(features[indices]), targets[indices])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            preds = net(features[split["val"]]).argmax(1).cpu()
        score = f1_score(targets[split["val"]].cpu(), preds, average="macro")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best = {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    idx = split["test"]
    with torch.no_grad():
        preds = net(features[idx]).argmax(1).cpu()
    truth = targets[idx].cpu()
    result = {"architecture": name, "epochs": epochs, "best_epoch": best_epoch,
              "validation_macro_f1": float(best_score), "test_accuracy": accuracy_score(truth, preds),
              "test_macro_f1": f1_score(truth, preds, average="macro"),
              "test_report": classification_report(truth, preds, target_names=labels, output_dict=True),
              "confusion_matrix": confusion_matrix(truth, preds).tolist(), "labels": labels}
    torch.save({"architecture": name, "labels": labels, "head": best}, OUT / f"{name}.pt")
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(name, best_epoch, best_score, result["test_accuracy"], flush=True)


def select():
    scores = {n: json.loads((OUT / f"{n}.json").read_text())["validation_macro_f1"]
              for n in ARCHITECTURES}
    name = max(scores, key=scores.get)
    # Keep the web model usable offline. AlexNet uses its published ImageNet
    # checkpoint at first launch because its backbone exceeds GitHub's file limit.
    if name != "alexnet":
        extractor, _ = backbone(name, pretrained=True)
        torch.save(extractor.state_dict(), OUT / "backbone.pt")
    elif (OUT / "backbone.pt").exists():
        (OUT / "backbone.pt").unlink()
    (OUT / "selected.json").write_text(json.dumps({"architecture": name}, indent=2))
    shutil.copyfile(DATA / "dataset.json", OUT / "dataset.json")
    print(f"Selected {name} by validation macro-F1", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=ARCHITECTURES)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TORCH_HOME", str(DATA))
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    if args.select:
        select()
    else:
        with (DATA / "manifest.csv").open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for name in [args.model] if args.model else ARCHITECTURES:
            train(name, rows, device, args.epochs)
        if not args.model:
            select()
