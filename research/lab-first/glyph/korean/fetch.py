"""Download pinned original research files and verify every byte."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets/Nasser4963/jamo-gold/resolve/f2afeb73a78567ba06350180b298f7621fdbde1c/"
GH = "https://raw.githubusercontent.com/Nasser-Lim/jamo-bench/7f265025e6d8586c47df69a1f172088dc86f01ce/"


def download(entry):
    name, sha = entry
    prefix, rest = name.split("/", 1)
    uri = (HF if prefix == "hf" else GH) + rest
    file = ROOT / "source" / name
    file.parent.mkdir(exist_ok=True, parents=True)
    if not file.exists():
        r = requests.get(uri, timeout=40)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest() == sha, name
        file.write_bytes(r.content)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == sha, name


def main():
    files = json.loads((ROOT / "source_hashes.json").read_text())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, files.items()))
    print("Verified", len(files), "files")


if __name__ == "__main__":
    main()
