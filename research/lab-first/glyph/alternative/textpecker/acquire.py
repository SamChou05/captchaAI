"""Retrieve bounded, revision-checked samples of the original source boxes."""

import hashlib
import io
import json
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

BASE = (
    "https://datasets-server.huggingface.co/rows?dataset=CIawevy%2FTextPecker-1.5M&config=default"
)
REV = "cbe759b6ff67f96b43861369a02829a1d2328042"


def get(url):
    cmd = ["curl", "-fsSL", "--retry", "8", "--retry-max-time", "600", "--max-time", "55", url]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if p.returncode:
        raise RuntimeError(
            f"Fetch failed ({p.returncode}). Retry after the viewer rate limit resets."
        )
    return p.stdout


def metadata(key):
    split, offset = key
    f = Path("meta") / f"{split}_{offset}.json"
    if not f.exists():
        blob = get(BASE + f"&split={split}&offset={offset}&length=100")
        f.write_bytes(blob)
    return json.loads(f.read_text())["rows"]


def convert(row, split):
    item = row["row"]
    path = item["class"]
    if not item["ori_bbox"]:
        return
    kind = None
    if "atlas" in path.lower() or "lex" in path.lower():
        kind = "en"
    if split == "train" and "hanzi_writer" in path:
        kind = "synthetic"
    if not kind:
        return
    url = item["images"][0]["src"]
    assert "/" + REV + "/" in url
    lab = item["conversations"][-1]["content"]
    return {
        "key": f"{split}-{row['row_idx']}",
        "id": item["id"],
        "split": split,
        "source": kind,
        "generator": path.split("/")[0],
        "file": path,
        "url": url,
        "bbox": list(map(float, item["ori_bbox"])),
        "target": int(bool(re.search(r"<#+>", lab))),
    }


def select(items):
    result = []
    used = set()
    counts = {"en": 0, "synthetic": 0}
    # Test rows first; exclude shared source images across splits and allow one box per source image.
    for r in sorted(items, key=lambda x: (x["split"], hashlib.sha256(x["key"].encode()).digest())):
        if r["file"] in used:
            continue
        used.add(r["file"])
        if r["split"] == "train":
            counts[r["source"]] += 1
            if counts[r["source"]] > 320:
                continue
        result.append(r)
    # Supplementary fresh examples from the two newer generators, kept apart
    # from the initially selected training images.
    used = {r["file"] for r in result}
    counts = {"Qwen_Image": 0, "SeedDream3.0": 0}
    for r in sorted(items, key=lambda x: hashlib.sha256(x["key"].encode()).digest()):
        gen = r["generator"]
        if gen in counts and counts[gen] < 64 and r["file"] not in used:
            result.append({**r, "split": "fresh"})
            used.add(r["file"])
            counts[gen] += 1
    return result


def crop(r):
    fp = Path("crops") / (r["key"] + ".png")
    if fp.exists():
        return
    raw = get(r["url"])
    with Image.open(io.BytesIO(raw)) as im:
        x1, y1, x2, y2 = r["bbox"]
        crop = im.crop((math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))
        crop.convert("RGB").save(fp)


def main():
    Path("meta").mkdir(exist_ok=True)
    Path("crops").mkdir(exist_ok=True)
    specs = [(s, i) for s, n in [("train", 4500), ("test", 1061)] for i in range(0, n, 100)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        items = []
        for (key, _), rows in zip(specs, pool.map(metadata, specs), strict=True):
            items.extend(t for row in rows if (t := convert(row, key)) is not None)
    chosen = select(items)
    payload = [{k: v for k, v in t.items() if k != "url"} for t in chosen]
    Path("items.jsonl").write_text("".join(json.dumps(t) + "\n" for t in payload))
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(crop, chosen))


if __name__ == "__main__":
    main()
