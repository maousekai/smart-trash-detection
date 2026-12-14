"""Add six training views per approved Commons photograph after splitting."""
import csv
import hashlib
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from ai_server.taxonomy import LABELS
from ai_server.train.prepare import DATA, IMAGE_SIZE, ROOT, dhash
from ai_server.train.samples import manifest, sha256

COLLECTION = ROOT / "collected"


def variants(image):
    size = (IMAGE_SIZE, IMAGE_SIZE)
    base = image.resize(size, Image.Resampling.BILINEAR)
    yield "original", base
    yield "mirror", ImageOps.mirror(base)
    for degrees in (-12, 12):
        rotated = base.rotate(degrees, resample=Image.Resampling.BILINEAR)
        yield f"rotate{degrees}", ImageOps.fit(rotated.crop((21, 21, 203, 203)), size)
    yield "dark", ImageEnhance.Brightness(base).enhance(.83)
    yield "bright", ImageEnhance.Brightness(base).enhance(1.15)


def main():
    rows, summary = manifest()
    rows = [row for row in rows if row["source"] != "commons"]
    seen = {row["sha256"] for row in rows}
    fingerprints = json.loads((DATA / "fingerprints.json").read_text(encoding="utf-8"))
    count = Counter()
    with (COLLECTION / "manifest.csv").open(encoding="utf-8", newline="") as src:
        for item in csv.DictReader(src):
            path = COLLECTION / item["path"]
            label = item["label"]
            if label not in LABELS or sha256(path) != item["sha256"]:
                raise ValueError(f"Unexpected label or content for {path}")
            count[label] += 1
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                fingerprint = dhash(rgb)
                if item["sha256"] in fingerprints or any(
                        (fingerprint ^ old).bit_count() <= 3 for old in fingerprints.values()):
                    raise ValueError(f"Duplicate or near duplicate at {path}")
                fingerprints[item["sha256"]] = fingerprint
                for kind, view in variants(rgb):
                    digest = item["sha256"] if kind == "original" else hashlib.sha256(view.tobytes()).hexdigest()
                    if digest in seen:
                        raise ValueError(f"Duplicate image at {path} ({kind})")
                    seen.add(digest)
                    np.save(DATA / "images" / f"{digest}.npy", np.asarray(view))
                    rows.append(dict(source="commons", member=item["path"] + "#" + kind,
                                     label=label, sha256=digest, split="train"))
    summary["source_images"]["commons"] = sum(count.values())
    summary["commons_originals_by_label"] = count
    summary["commons_train_samples"] = sum(row["source"] == "commons" for row in rows)
    for label in LABELS:
        summary["split_by_label"][label] = Counter(r["split"] for r in rows if r["label"] == label)
    path = DATA / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary["manifest_sha256"] = sha256(path)
    (DATA / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(manifest()[1])


if __name__ == "__main__":
    main()
