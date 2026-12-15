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


def augment(x, rng, flip, brightness, shift, degrees=15, zoom=.12):
    """One resampling step for flip, scale, rotation and translation per image."""
    n = len(x)
    angle = np.deg2rad(rng.uniform(-degrees, degrees, n))
    scale = rng.uniform(1 - zoom, 1 + zoom, n)
    mirror = np.where(rng.random(n) < flip, -1, 1)
    dx, dy = rng.uniform(-shift, shift, (2, n)) * (2 / SIZE)
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    theta = np.stack((mirror * c, -s, dx, mirror * s, c, dy), axis=1).reshape(n, 2, 3)
    grid = torch.nn.functional.affine_grid(x.new_tensor(theta), x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    gain = x.new_tensor(rng.uniform(1 - brightness, 1 + brightness, n))
    return ((x + 1) * gain[:, None, None, None] - 1).clamp_(-1, 1)
