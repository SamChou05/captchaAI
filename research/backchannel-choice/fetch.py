"""Fetch the pinned public ZIP members and model weights into an external directory."""

import csv
import hashlib
import struct
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def sources():
    with (ROOT / "sources.csv").open() as f:
        return list(csv.DictReader(f))


def correct(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def verify(work):
    for row in sources():
        if not correct(work / row["local"], row["sha256"]):
            raise ValueError(f"Missing or changed input: {row['local']}")
    expected = {row["local"] for row in sources() if "_response_" in row["local"]}
    if expected != {f.name for f in work.glob("*_response_*.wav")}:
        raise ValueError("Unexpected response tracks")


def retrieve(row):
    headers = {}
    if row["start"]:
        start = int(row["start"])
        size = int(row["size"])
        last = start + size + 511
        headers["Range"] = f"bytes={start}-{last}"
    for attempt in range(4):
        try:
            with requests.get(
                row["source"], headers=headers, stream=True, timeout=(10, 75)
            ) as r:
                r.raise_for_status()
                if headers and not r.headers.get("content-range", "").startswith(
                    f"bytes {start}-{last}/"
                ):
                    raise ValueError("Server returned unexpected byte range")
                data = r.content
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2)
    if headers:
        # The selected members each fit on one volume of the split ZIP.
        if data[:4] != b"PK\x03\x04":
            raise ValueError("Missing local ZIP header")
        position = 30 + sum(struct.unpack_from("<HH", data, 26))
        data = zlib.decompress(data[position : position + size], -15)
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("SHA-256 mismatch for " + row["local"])
    return data


def main(work):
    if work.is_relative_to(ROOT.parents[1]):
        raise ValueError("Choose a working directory outside the project")
    work.mkdir(exist_ok=True, parents=True)

    def get(row):
        path = work / row["local"]
        if correct(path, row["sha256"]):
            return
        data = retrieve(row)
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)

    with ThreadPoolExecutor(4) as workers:
        list(workers.map(get, sources()))
    verify(work)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
