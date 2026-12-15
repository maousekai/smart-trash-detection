"""Re-fetch the curated records, or discover candidates for a future manual review."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
HEADERS = {"User-Agent": "SmartTrashResearch/1.0 (https://github.com/nkhhieu123/smart-trash-detection)"}


def discover(rows, output):
    categories = sorted({(row["label"], row["category"]) for row in rows})
    with output.open("x", encoding="utf-8") as stream:
        for label, category in categories:
            params = dict(action="query", generator="categorymembers", gcmtitle="Category:" + category,
                          gcmtype="file", gcmlimit=50, prop="imageinfo", iiurlwidth=500,
                          iiprop="url|size|mime|extmetadata|sha1", format="json", formatversion=2,
                          iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl|AttributionRequired")
            res = requests.get("https://commons.wikimedia.org/w/api.php", params=params,
                               headers=HEADERS, timeout=45)
            res.raise_for_status()
            for page in res.json().get("query", {}).get("pages", []):
                info = page["imageinfo"][0]
                license_name = info["extmetadata"].get("LicenseShortName", {}).get("value", "")
                if info["mime"] == "image/jpeg" and (
                        license_name.startswith(("CC BY ", "CC BY-SA ")) or
                        license_name in ("Public domain", "CC0")):
                    record = dict(candidate=label, category=category, page=page)
                    print(json.dumps(record, ensure_ascii=False), file=stream)
            time.sleep(1)


def restore(rows):
    for row in rows:
        path = ROOT / row["path"]
        if path.exists():
            data = path.read_bytes()
        else:
            response = requests.get(row["image"], headers=HEADERS, timeout=45)
            response.raise_for_status()
            data = response.content
            time.sleep(1)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed, check attribution before use: {row['url']}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    print(f"Verified {len(rows)} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", type=Path, metavar="NEW.jsonl")
    args = parser.parse_args()
    with (ROOT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        approved = list(csv.DictReader(f))
    if args.discover:
        discover(approved, args.discover)
    else:
        restore(approved)
