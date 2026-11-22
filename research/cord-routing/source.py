"""Retrieve just the HANDLOOM model, its code, and 110 real test records."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REV = "4b23ef54ccb85d814965f8ae1c22e91f3e5171ed"
BASE = f"https://raw.githubusercontent.com/vainaviv/handloom/{REV}/"
TREE = f"https://api.github.com/repos/vainaviv/handloom/git/trees/{REV}?recursive=1"
PREFIX = "data/real_data/real_data_for_tracer"
CHECKPOINT = "models/tracer/tracer_model.pth"
SOURCE_FILES = [
    "handloom_pipeline/tracer.py",
    "model_training/config.py",
    "model_training/src/model.py",
    "model_training/src/resnet.py",
    "model_training/src/resnet_dilated.py",
    "analytic_tracer/simple_uncertain_trace_single.py",
    "analytic_tracer/utils/utils.py",
    CHECKPOINT,
] + [f"{PREFIX}/test/{n:05}.npy" for n in range(110)]


def blob_sha(data):
    prefix = f"blob {len(data)}\0".encode()
    return hashlib.sha1(prefix + data).hexdigest()


def manifest(folder, download=False):
    index = folder / "handloom-tree.json"
    if download and not index.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(TREE, timeout=60) as f:
            index.write_bytes(f.read())
    tree = json.loads(index.read_text())
    if tree["sha"] != REV or tree["truncated"]:
        raise ValueError(f"Expected complete Git tree at {REV}")
    return {
        item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"
    }


def verify(folder, download=False):
    files = manifest(folder, download)

    def check(filename):
        dest = folder / filename
        if download and not dest.exists():
            with urlopen(BASE + filename, timeout=120) as f:
                raw = f.read()
            if blob_sha(raw) != files[filename]:
                raise ValueError(f"Invalid download of {filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        elif blob_sha(dest.read_bytes()) != files[filename]:
            raise ValueError(f"Unexpected local contents of {filename}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, SOURCE_FILES))
    return files


def splits(files):
    """Photo IDs from the original PNGs, cross-checked against raw record identity."""
    train = {sha for name, sha in files.items() if name.startswith(PREFIX + "/train/")}
    train_images = {
        sha for name, sha in files.items() if name.startswith(PREFIX + "_viz/train/")
    }
    test = {}
    for k in range(110):
        raw = files[f"{PREFIX}/test/{k:05}.npy"]
        photo = files[f"{PREFIX}_viz/test/{k}.png"]
        assert (raw in train) == (photo in train_images)
        test[k] = (photo, photo in train_images)
    return test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    files = verify(args.folder, download=True)
    overlap = sum(seen for _, seen in splits(files).values())
    print(
        f"Verified {len(SOURCE_FILES)} source files. {overlap}/110 records overlap train."
    )
