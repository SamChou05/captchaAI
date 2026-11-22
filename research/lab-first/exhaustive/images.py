"""Download only selected official COCO images, with a pinned mirror fallback."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = (
    "https://s3.amazonaws.com/images.cocodataset.org/val2017/",
    "https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f/val2017/",
)


def fetch(r):
    name = r["image"]
    dst = Path("images") / name
    if dst.exists():
        return
    tmp = dst.with_suffix(".part")
    for src in SOURCES:
        command = ["curl", "-fsL", "--retry", "1", "--max-time", "45", src + name, "-o", tmp]
        if subprocess.run(command, check=False).returncode == 0:
            tmp.replace(dst)
            return
    raise RuntimeError(name)


if __name__ == "__main__":
    Path("images").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, map(json.loads, Path("sample.jsonl").read_text().splitlines())))
