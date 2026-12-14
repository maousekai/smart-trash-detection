"""Validate the shared manifest, balance each training epoch and augment train only."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image

from ai_server.scratch import SIZE, resize
from ai_server.taxonomy import LABELS
from ai_server.train.prepare import DATA


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder=DATA):
    summary = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    path = folder / "manifest.csv"
    if sha256(path) != summary["manifest_sha256"]:
        raise ValueError("manifest.csv has changed. Run prepare again.")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    counts = defaultdict(Counter)
    seen = set()
    for row in rows:
        digest = row["sha256"]
        if digest in seen:
            raise ValueError("Duplicate image in manifest")
        seen.add(digest)
        counts[row["label"]][row["split"]] += 1
    if (counts != summary["split_by_label"] or set(counts) != set(LABELS)
            or any(set(v) != {"train", "val", "test"} for v in counts.values())):
        raise ValueError("Expected all seven labels in each split and matching counts")
    return rows, summary


def load_split(rows, split, folder=DATA):
    part = [r for r in rows if r["split"] == split]
    images = np.empty((len(part), SIZE, SIZE, 3), dtype=np.uint8)
    for i, row in enumerate(part):
        array = np.load(folder / "images" / (row["sha256"] + ".npy"), allow_pickle=False)
        images[i] = resize(Image.fromarray(array))
    labels = list(LABELS)
    return torch.from_numpy(images), torch.tensor([labels.index(r["label"]) for r in part])


def balanced_indices(targets, rng):
    """Draw equal counts. Shuffle each class before reusing any of its examples."""
    count = len(targets) // len(LABELS)
    groups = []
    for label in range(len(LABELS)):
        ids = np.flatnonzero(targets.numpy() == label)
        if not len(ids):
            raise ValueError(f"Empty class {label}")
        draws = [rng.permutation(ids) for _ in range((count + len(ids) - 1) // len(ids))]
        groups.append(np.concatenate(draws)[:count])
    return torch.from_numpy(rng.permutation(np.concatenate(groups)))


def augment(x, rng, flip, brightness, shift):
    """Horizontal flip, translation with reflected edges and brightness jitter."""
    if shift:
        padded = torch.nn.functional.pad(x, [shift] * 4, mode="reflect")
        offsets = rng.integers(0, 2 * shift + 1, (len(x), 2))
        x = torch.stack([img[:, y:y+SIZE, z:z+SIZE] for img, (y, z) in zip(padded, offsets)])
    mask = x.new_tensor(rng.random(len(x)) < flip, dtype=torch.bool)[:, None, None, None]
    x = torch.where(mask, x.flip(3), x)
    scale = x.new_tensor(rng.uniform(1 - brightness, 1 + brightness, len(x)))
    return ((x + 1) * scale[:, None, None, None] - 1).clamp_(-1, 1)
