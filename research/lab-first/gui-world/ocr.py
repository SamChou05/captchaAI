"""Read English text from the public PNGs with local Tesseract."""

import hashlib
import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


def main():
    rows = json.loads(Path("manifest.json").read_text())
    files = {p for r in rows for k in ["reference", "direct", "mark"] for p in r[k]}
    cache = Path("ocr")
    cache.mkdir(exist_ok=True)
    unique = {}
    checksums = {}
    for p in files:
        src = Path("data") / p
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        unique[digest] = src
        checksums[p] = digest
    print(len(files), len(unique), flush=True)
    Path("digests.json").write_text(json.dumps(checksums, sort_keys=True))

    def recognize(k):
        dest = cache / (k + ".txt")
        if dest.exists():
            return
        with Image.open(unique[k]) as im:
            im = im.convert("L")
            im.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
            data = io.BytesIO()
            im.save(data, format="PPM")
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "11", "-l", "eng"],
            input=data.getvalue(),
            capture_output=True,
            check=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
        dest.write_bytes(result.stdout)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(recognize, unique)):
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
