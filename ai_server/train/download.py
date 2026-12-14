"""Fetch the three public archives used in the experiment, checking hashes before use."""
import hashlib
import requests

from ai_server.train.prepare import ARCHIVES, DATA

CHECKSUMS = {
    "karan": "cb69b58bfd3410520faa9609406a3c11ad586810a8230a262f1e1b03ed7e4a9f",
    "trashnet": "ed00660de036dc65ac34e412f64d3cbed8dae064b145cfcbe86134e000741ae0",
    "sumn2u": "af6999d71c5bdf64e19030fe4d8a40086d36b2c3abda5d0fc93fc5069967efaf",
}


def valid(path, source):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == CHECKSUMS[source]


def download():
    DATA.mkdir(exist_ok=True)
    for source, dataset in ARCHIVES.items():
        dest = DATA / f"{source}.zip"
        if dest.exists() and valid(dest, source):
            print(f"{source} OK", flush=True)
            continue
        if dest.exists():
            raise ValueError(f"Unexpected archive hash. Move {dest} aside before retrying.")
        temp = dest.with_suffix(".part")
        for base in ("https://www.kaggle.com/api/v1", "https://api.kaggle.com/v1"):
            print(f"Downloading {dataset}", flush=True)
            try:
                with requests.get(f"{base}/datasets/download/{dataset}", stream=True,
                                  timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with temp.open("wb") as f:
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
                if valid(temp, source):
                    temp.replace(dest)
                    break
            except requests.RequestException as ex:
                print(type(ex).__name__, flush=True)
            finally:
                temp.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Could not fetch the verified ZIP. Place the matching archive "
                               f"from https://www.kaggle.com/datasets/{dataset} at {dest}.")


if __name__ == "__main__":
    download()
