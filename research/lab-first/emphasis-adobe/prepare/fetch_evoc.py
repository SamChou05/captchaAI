"""Fetch just the emphasis waveforms and check published SHA-256 digests."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

rev = "5098f7f6234f4502df696987b4569f96738c3da6"
repo = "wizzzzzzzzz/E-VOC"
listing = Path("E-VOC.json")
if not listing.exists():
    response = requests.get(
        f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true",
        timeout=90,
    )
    response.raise_for_status()
    listing.write_bytes(response.content)
meta = json.loads(listing.read_text())
assert meta["sha"] == rev
root = Path("evoc")
url = "https://huggingface.co/datasets/wizzzzzzzzz/E-VOC/resolve/" + meta["sha"] + "/"
labels = Path("evoc.csv")
if not labels.exists():
    r = requests.get(url + "labels/Task3_Emphasis.csv", timeout=60)
    r.raise_for_status()
    labels.write_bytes(r.content)
assert (
    hashlib.sha256(labels.read_bytes()).hexdigest()
    == "cd8d78f9331e5b1d079f13efd8c6ae29409e297600de74cdca7bafc8cd715465"
)
items = [
    i
    for i in meta["siblings"]
    if "data/task3_emphasis/" in i["rfilename"] and i["rfilename"].endswith(".wav")
]
session = requests.Session()
session.mount("https://", HTTPAdapter(pool_maxsize=12))


def valid(data, i):
    if len(data) != i["size"]:
        return False
    if "lfs" in i:
        return hashlib.sha256(data).hexdigest() == i["lfs"]["sha256"]
    return (
        hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == i["blobId"]
    )


def job(i):
    path = i["rfilename"]
    p = root / path.removeprefix("data/task3_emphasis/")
    if p.exists() and valid(p.read_bytes(), i):
        return
    for n in range(4):
        try:
            r = session.get(url + path, timeout=25)
            r.raise_for_status()
            assert valid(r.content, i)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r.content)
            return
        except requests.RequestException:
            if n == 3:
                raise
            time.sleep(2**n)


with ThreadPoolExecutor(max_workers=12) as pool:
    for k, _ in enumerate(pool.map(job, items)):
        if k % 80 == 0:
            print(k, flush=True)
