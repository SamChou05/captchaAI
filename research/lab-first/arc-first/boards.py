"""Render blinded starting-board packets from numeric public demo observations."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

# Public Liu et al. dataset, index.json at the revision pinned in fetch.py.
PALETTE = [
    "#FFFFFF",
    "#CCCCCC",
    "#999999",
    "#666666",
    "#333333",
    "#000000",
    "#E53AA3",
    "#FF7BCC",
    "#F93C31",
    "#1E93FF",
    "#88D8F1",
    "#FFDC00",
    "#FF851B",
    "#921231",
    "#4FCC30",
    "#A356D6",
]
CONTROLS = {
    1: "Up",
    2: "Down",
    3: "Left",
    4: "Right",
    5: "Space",
    6: "Click",
    7: "Undo",
}


def boards(folder):
    games = {}
    for file in sorted(folder.glob("train-*.parquet")):
        pf = pq.ParquetFile(file)
        for b in pf.iter_batches(batch_size=1, columns=["env", "trajectory"]):
            game = b.column(0)[0].as_py()
            if game in games:
                continue
            msg, _ = json.JSONDecoder().raw_decode(b.column(1)[0].as_py(), 1)
            d = msg["data"]
            if str(d["action_input"]["id"]) != "0":
                continue
            games[game] = {"frame": d["frame"][-1], "actions": d["available_actions"]}
    assert len(games) == 24
    return games


def info(r):
    f = np.asarray(r["frame"])
    assert f.shape == (64, 64)
    _, counts = np.unique(f, return_counts=True)
    return {
        "actions": r["actions"],
        "ncolors": len(counts),
        "occupied": 1 - counts.max() / 4096,
        "edges": float(np.mean([np.mean(np.diff(f, axis=i) != 0) for i in (0, 1)])),
    }


def make(folder, games, ids, seed):
    folder.mkdir(exist_ok=True, parents=True)
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    for k in range(0, len(order), 4):
        packet = Image.new("RGB", (1000, 988), "white")
        draw = ImageDraw.Draw(packet)
        for n, key in enumerate(order[k : k + 4]):
            r = games[ids[key]]
            x = (n % 2) * 500 + 34
            y = (n // 2) * 494 + 74
            draw.text((x, y - 60), key, fill="black", font_size=20)
            draw.text(
                (x, y - 34),
                "  ".join(CONTROLS[c] for c in r["actions"]),
                fill="black",
                font_size=16,
            )
            for yy, row in enumerate(r["frame"]):
                for xx, color in enumerate(row):
                    a = x + xx * 6
                    b = y + yy * 6
                    draw.rectangle((a, b, a + 5, b + 5), fill=PALETTE[color])
            for t in (0, 16, 32, 48, 63):
                draw.text((x + 6 * t, y + 391), str(t), fill="black", font_size=14)
                draw.text((x - 24, y + 6 * t), str(t), fill="black", font_size=14)
        packet.save(folder / f"sheet{k // 4 + 1}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    a = parser.parse_args()
    games = boards(a.parquet_dir)
    names = sorted(games)
    random.Random(74).shuffle(names)
    ids = {f"B{n:02d}": g for n, g in enumerate(names, 1)}
    for i in (1, 2):
        make(a.out_dir / f"reader{i}", games, ids, 800 + i)
    report = {key: {"game": g, **info(games[g])} for key, g in ids.items()}
    (a.out_dir / "board_info.json").write_text(json.dumps(report, indent=2) + "\n")
