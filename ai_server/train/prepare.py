"""Build one deduplicated, class-stratified split for all models."""
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

from ai_server.taxonomy import LABELS, SOURCE_LABELS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".training-data"
ARCHIVES = {"karan": "karansolanki01/garbage-classification",
            "trashnet": "feyzazkefe/trashnet", "sumn2u": "sumn2u/garbage-classification-v2"}
IMAGE_SIZE = 224
SEED = 42


def dhash(img):
    gray = np.asarray(img.resize((9, 8), Image.Resampling.LANCZOS).convert("L"))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")


def main():
    images = DATA / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    parents = []
    hashes = []
    bands = defaultdict(list)
    counts = Counter()
    exact = {}

    def group(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for source in ARCHIVES:
        with zipfile.ZipFile(DATA / f"{source}.zip") as archive:
            for name in sorted(archive.namelist()):
                path = PurePosixPath(name)
                if source == "sumn2u" and path.parts[0] != "original":
                    continue
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    continue
                label = SOURCE_LABELS[path.parent.name.lower()]
                data = archive.read(name)
                counts[source] += 1
                digest = hashlib.sha256(data).hexdigest()
                index = len(rows)
                parents.append(index)
                rows.append((source, name, label, digest))
                if digest in exact:
                    parents[index] = group(exact[digest])
                    hashes.append(0)
                    continue
                with Image.open(io.BytesIO(data)) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    fingerprint = dhash(img)
                    resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
                    np.save(images / f"{digest}.npy", np.asarray(resized))
                exact[digest] = index
                hashes.append(fingerprint)
                # Four 16-bit bands find every pair within three changed bits.
                for shift in range(0, 64, 16):
                    bucket = bands[(shift, (fingerprint >> shift) & 65535)]
                    for candidate in bucket:
                        if (hashes[candidate] ^ fingerprint).bit_count() <= 3:
                            parents[group(index)] = group(candidate)
                    bucket.append(index)
        print(source, counts[source], flush=True)

    (DATA / "fingerprints.json").write_text(
        json.dumps({digest: hashes[index] for digest, index in exact.items()}), encoding="utf-8")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[group(i)].append(row)
    by_label = defaultdict(list)
    conflicts = 0
    for members in groups.values():
        if len({row[2] for row in members}) > 1:
            conflicts += len(members)
            continue
        representative = min(members, key=lambda row: row[3])
        by_label[representative[2]].append(representative)
    rng = random.Random(SEED)
    splits = defaultdict(Counter)
    with (DATA / "manifest.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["source", "member", "label", "sha256", "split"])
        for label in LABELS:
            samples = sorted(by_label[label])
            rng.shuffle(samples)
            n = len(samples)
            for i, row in enumerate(samples):
                split = "train" if i < int(.8*n) else "val" if i < int(.9*n) else "test"
                writer.writerow([*row, split])
                splits[label][split] += 1
    summary = {"seed": SEED, "source_images": counts, "conflicting_images": conflicts,
               "split_by_label": splits, "manifest_sha256": hashlib.sha256(
                   (DATA / "manifest.csv").read_bytes()).hexdigest()}
    (DATA / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
