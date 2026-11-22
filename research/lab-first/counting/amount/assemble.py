"""Join the quantity votes and blind predictions across generators."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(file):
    records = list(map(json.loads, file.read_text().splitlines()))
    out = {r["id"]: r for r in records}
    assert len(records) == len(out)
    return out


def reader(folder):
    mapping = json.loads((folder / "mapping.json").read_text())
    results = {}
    for filename in (folder / "blind").glob("*/answers.csv"):
        with filename.open() as file:
            for code, choice in csv.reader(file):
                k = mapping[code]
                assert k not in results
                results[k] = int(choice)
    return results


def mappings(folder):
    labels = load(folder / "labels.jsonl")
    menu_path = folder / "menu.jsonl"
    menu = load(menu_path if menu_path.is_file() else folder / "qwen.jsonl")
    image_count = load(folder / "numeric.jsonl")
    is_present = load(folder / "present.jsonl")
    models = reader(folder)
    use = [r for r in labels.values() if r["family"] >= 15]
    mapping = {0: 0, 2: 1, 3: 2}
    rows = []
    for r in use:
        k = r["id"]
        rows.append(
            {
                "id": k,
                "family": r["family"],
                "generator": r["model"],
                "image": r["image_id"],
                "target": mapping[r["target"]],
                "votes": [mapping[y] for y in r["answers"]],
                "workers": r["workers"],
                "codex": np.eye(3)[mapping[models[k]]],
                "qwen": np.asarray(menu[k]["probs"])[[0, 2, 3]],
                "count": image_count[k]["probs"],
                "presence": is_present[k]["probs"][1],
            }
        )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--save", required=True, type=Path)
    args = ap.parse_args()
    data = [r for folder in args.folders for r in mappings(folder)]
    assert len({r["id"] for r in data}) == len(data)
    assert len({r["family"] for r in data}) == 8
    assert all(len(set(r["workers"])) == 5 for r in data)
    fields = {k: np.array([r[k] for r in data]) for k in data[0]}
    np.savez_compressed(args.save, **fields)
