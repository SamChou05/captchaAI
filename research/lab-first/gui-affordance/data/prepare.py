"""Prepare and audit the complete Taperception join. Requires Python 3.11+, Pillow and curl."""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RICO = "https://storage.googleapis.com/crowdstf-rico-uiuc-4540/rico_dataset_v0.1"
TAP = (
    "https://raw.githubusercontent.com/google-research-datasets/taperception/"
    "0b225047b57a652ceea649355ae4b0758af58034/rico_tap_annotations_idsonly.csv"
)
SOURCES = {
    "tap.csv": (
        TAP,
        "dca792297427207ad42bd0710d15e465957c398808b8db9e80e3e1395d1b9c32",
    ),
    "ui_details.csv": (
        f"{RICO}/ui_details.csv",
        "0b80662bf5e06a480dcf382f64510a93107e5018ec56453ccff082ae4e4f4bc6",
    ),
    "unique_uis.tar.gz": (
        f"{RICO}/unique_uis.tar.gz",
        "53f0374357273f22aee5359b7d9254b4bd9fc80f4f0c3aa9133899ee2d6976f1",
    ),
}


def main():
    for name, (url, expected) in SOURCES.items():
        path = ROOT / name
        source = path
        if not path.exists():
            source = ROOT / (name + ".download")
            subprocess.run(
                ["curl", "-fL", "--retry", "2", "-C", "-", "-o", source, url],
                check=True,
            )
        with source.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(
                f"Unexpected checksum for {source}. Inspect the file before retrying."
            )
        if source != path:
            source.replace(path)
    for script in ("extract.py", "join.py", "audit.py"):
        subprocess.run([sys.executable, ROOT / script], check=True)


if __name__ == "__main__":
    main()
