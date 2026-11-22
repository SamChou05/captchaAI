"""Download the public sources in sources.json into the current scratch directory."""

import hashlib
import json
import subprocess
from pathlib import Path


def valid(path, source):
    if not path.exists() or path.stat().st_size != source["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == source["sha256"]


def download(name, source):
    dest = Path(name)
    if valid(dest, source):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "-o", str(temp), source["url"]], check=True
    )
    if not valid(temp, source):
        raise ValueError(f"Source size or checksum changed: {dest}")
    temp.replace(dest)


if __name__ == "__main__":
    sources = json.loads(Path(__file__).with_name("sources.json").read_text())
    for name, source in sources.items():
        download(name, source)
    print(f"Validated {len(sources)} files.")
