"""Fetch pinned public replay files into the current scratch directory."""

import argparse
import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ORIGINAL = "https://huggingface.co/datasets/magic-sword/arc_agi_3_public_demo_human_testing/resolve/455b7c58eaa9d5ea05f91cd1b5b603121599e758/"
COMPARISON = "https://huggingface.co/datasets/hellohawaii/ARC3-human-think-aloud/resolve/39166afb488d06fe34d19b1ea3c47928ba506c66/"
BLOG = "https://arcprize.org/blog/arc-agi-3-human-dataset"
RAW = "https://api.kaggle.com/v1/datasets/download/magicsword001/arc-agi-3-public-demo-human-testing"
RAW_SHA = "347a4fdba7075babc84b263273122d623fadbe5183b76daa6850534d72039a7c"
MANIFEST_SHA = "ec6713563a2845cbc17c11945ce4fab97cca39e966e43ac4739acc02971b9f27"
MANIFEST = Path("cache/manifest.json")


def check(path, digest):
    if digest:
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest


def fetch(job):
    url, path, digest = job
    if path.exists():
        check(path, digest)
        return
    partial = path.with_suffix(".partial")
    for attempt in range(4):
        try:
            with urlopen(url, timeout=50) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            check(partial, digest)
            partial.replace(path)
            return
        except (TimeoutError, URLError):
            if attempt == 3:
                raise RuntimeError("Public source download failed") from None
            time.sleep(2**attempt)


def timelines():
    check(MANIFEST, MANIFEST_SHA)
    records = json.loads(MANIFEST.read_text())["files"]
    subset = [
        r for r in records if re.search(r"/timeline(?:_01)?\.json\.gz$", r["path"])
    ]
    assert len(subset) == 394
    return subset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Include source JSONL ZIP, official table and numeric comparison timelines",
    )
    args = parser.parse_args()
    entries = json.loads(Path("basefiles.json").read_text())
    jobs = [
        (ORIGINAL + e["path"], Path(Path(e["path"]).name), e["lfs"]["oid"])
        for e in entries
    ]
    if args.audit:
        jobs.extend(
            [(RAW, Path("raw.zip"), RAW_SHA), (BLOG, Path("official.html"), None)]
        )
        MANIFEST.parent.mkdir(exist_ok=True)
        fetch((COMPARISON + "manifest.json", MANIFEST, MANIFEST_SHA))
        for r in timelines():
            jobs.append(
                (COMPARISON + r["path"], MANIFEST.parent / r["sha256"], r["sha256"])
            )
    # Some contents may be shared by files; fetch each destination once.
    unique = {j[1]: j for j in jobs}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, unique.values()))
    print("Sources ready")


if __name__ == "__main__":
    main()
