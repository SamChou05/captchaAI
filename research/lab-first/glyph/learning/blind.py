"""Draw two fixed 128-label training packets and blind them for a vision reader."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from learn import acquire

sys.path.insert(0, str(HERE.parent / "immediate"))
from packet import INSTRUCTIONS, render


def sample(rows):
    score = np.log(np.maximum([r["ratio"] for r in rows], 1e-8))
    half = np.array([r["fold"] // 2 for r in rows])
    items = []
    for k in range(2):
        ix, weights = acquire(np.flatnonzero(half == k), abs(score), 128, 7400 + k)
        for i, w in zip(ix, weights, strict=True):
            items.append({"sample_id": rows[i]["sample_id"], "weight": w})
    rng = np.random.default_rng(64100)
    rng.shuffle(items)
    return {f"G{i:03}": m for i, m in enumerate(items, 1)}


def build(root, rows):
    lookup = {
        r["sample_id"]: r
        for r in map(json.loads, (root / "manifest.jsonl").read_text().splitlines())
    }
    items = sample(rows)
    assert len(items) == 256
    folder = Path("packet")
    folder.mkdir(exist_ok=False)
    instructions = (
        INSTRUCTIONS.replace("sheet_36", "sheet_32")
        .replace("The last sheet has one pair. ", "")
        .replace("281", "256")
    )
    (folder / "instructions.txt").write_text(instructions)
    cards = []
    for count, (uid, m) in enumerate(items.items(), 1):
        r = lookup[m["sample_id"]]
        with Image.open(root / r["crop_path"]) as pic:
            cards.append((uid, r["char"], pic.copy()))
        if len(cards) == 8:
            render(folder / f"sheet_{count // 8:02}.png", cards)
            cards = []
    Path("mapping.json").write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    data = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    build(Path(sys.argv[2]), data)
