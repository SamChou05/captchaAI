"""Retrieve the data annotations from the authors' public download pages."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import requests


def verify(p, sha):
    if not p.exists():
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha


if __name__ == "__main__":
    direct = json.loads(Path("sources.json").read_text())
    meta = json.loads(Path("links.json").read_text())
    for filename, record in direct.items():
        path = Path(filename)
        if verify(path, record["sha256"]):
            continue
        url = meta.get(filename, record["url"])
        data = requests.get(url, timeout=120)
        data.raise_for_status()
        if hashlib.sha256(data.content).hexdigest() != record["sha256"]:
            raise ValueError("Changed source " + filename)
        path.write_bytes(data.content)
    with ZipFile("physobjects.zip") as z:
        z.extractall()
