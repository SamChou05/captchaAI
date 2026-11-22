"""Download the pinned original benchmark into the private local work directory."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import requests

from dataset import ARCHIVE

REV = "4b7e03a4bcfefc466117310fb095f13ac5e57132"
DIGEST = "77ea1477ee567f963644092d5b775acdc5d1246b422f7a7d0869364d4454c103"
URL = (
    f"https://huggingface.co/datasets/xlangai/AgentNetBench/resolve/{REV}/test_data.zip"
)
SIZE = 434288943
PART = 16 * 1024 * 1024


def chunk(start):
    end = min(start + PART, SIZE) - 1
    for attempt in range(3):
        try:
            res = requests.get(
                URL,
                params=dict(part=start),
                headers={"Range": f"bytes={start}-{end}"},
                timeout=45,
            )
            res.raise_for_status()
            if len(res.content) != end - start + 1:
                raise ValueError("range length mismatch")
            return res.content
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise


def verify(path):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != DIGEST:
            raise ValueError("hash mismatch")


def main():
    if ARCHIVE.exists():
        verify(ARCHIVE)
    else:
        tmp = ARCHIVE.with_suffix(".partial")
        tmp.parent.mkdir(exist_ok=True)
        with ThreadPoolExecutor(6) as ex, tmp.open("wb") as out:
            for part in ex.map(chunk, range(0, SIZE, PART)):
                out.write(part)
        verify(tmp)
        tmp.replace(ARCHIVE)
    print("Verified", ARCHIVE)


if __name__ == "__main__":
    main()
