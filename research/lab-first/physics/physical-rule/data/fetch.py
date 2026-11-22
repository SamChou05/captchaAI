"""Fetch only the 320 frozen public VideoPhy-2 URLs and verify the hashes."""

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

LOCAL = threading.local()


def fetch(r):
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
    p = Path(r["path"])
    split = r["split"]
    assert r["url"].startswith(
        (
            f"https://videophysics2{split}videos.s3.us-east-2.amazonaws.com/",
            "https://storage.cdn-luma.com/dream_machine/",
        )
    )
    assert p == Path("videos") / (r["id"] + ".mp4")
    if p.exists():
        b = p.read_bytes()
    else:
        for i in range(3):
            try:
                res = LOCAL.s.get(r["url"], timeout=60)
                res.raise_for_status()
                b = res.content
                break
            except requests.RequestException:
                if i == 2:
                    raise
                time.sleep(0.25 + i)
    assert b[4:8] == b"ftyp"
    if not p.exists():
        tmp = p.with_suffix(".part")
        tmp.write_bytes(b)
        tmp.replace(p)
    return dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b))


def main():
    rows = list(map(json.loads, open("blind_manifest.jsonl")))
    Path("videos").mkdir(exist_ok=True)
    hashes = {}
    errors = {}
    with ThreadPoolExecutor(8) as pool:
        fs = {pool.submit(fetch, r): r["id"] for r in rows}
        for future in as_completed(fs):
            try:
                hashes[fs[future]] = future.result()
            except Exception as e:
                errors[fs[future]] = str(e)
            if len(hashes) % 40 == 0:
                print("received", len(hashes), "failed", len(errors), flush=True)
    if errors:
        Path("fetch_errors.json").write_text(json.dumps(errors, indent=2))
        raise RuntimeError(f"Failed to fetch {len(errors)} videos")
    check = Path("hashes.json")
    if check.exists():
        assert json.loads(check.read_text()) == hashes
    else:
        check.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
