"""Retrieve the original 2019 target taps, verifying the author's pinned CSVs."""

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/henningpohl/hcidata/fad8f707c9fbab3ea5f773dca5652d5d4d8f2067/data-raw/"
FILES = {
    "HandSize.csv": "6167c2b2f91a25df4dee91da3d6a8c65b62bbf36d393537c57323da680f0ed76",
    "HandSizeDevices.csv": "795f59b574cb3ffab2836242d4ae9440bc6a58db1e01ca34a295ff54234f914a",
}


def verify(name):
    path = ROOT / "sources" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError("Source checksum mismatch for " + name)
    return path


def fetch():
    (ROOT / "sources").mkdir(exist_ok=True)
    for name, sha in FILES.items():
        dest = ROOT / "sources" / name
        if not dest.exists():
            b = subprocess.check_output(["curl", "-fsSL", "--retry", "2", BASE + name])
            assert hashlib.sha256(b).hexdigest() == sha
            dest.write_bytes(b)
        verify(name)
    print("Verified the 27,000 source taps and physical device parameters.")


if __name__ == "__main__":
    fetch()
