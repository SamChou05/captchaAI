"""Cache full-resolution Tesseract word detections for the sampled renders."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sample import BASE


def extract(row):
    key = row["id"]
    target = Path("ocr") / f"{key}.tsv"
    image = BASE / "images" / f"slide_{key}.png"
    if not image.exists():
        return False
    if not target.exists():
        result = subprocess.run(
            ["tesseract", str(image), "stdout", "-l", "eng", "--psm", "11", "tsv"],
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            capture_output=True,
            check=True,
        )
        target.write_bytes(result.stdout)
    return True


if __name__ == "__main__":
    Path("ocr").mkdir(exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=4) as executor,
        open("manifest.jsonl") as records,
    ):
        print(sum(executor.map(extract, map(json.loads, records))))
