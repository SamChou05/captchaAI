"""Join the frozen reader percentages, Qwen probabilities and manifest IDs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import INFO, ROOT, prepare


def collect_reader(rows):
    key = {f"C{i:03d}": uid for i, uid in enumerate(prepare.order(rows, "full"), 1)}
    assert key == json.loads((prepare.ROOT / "key_full.json").read_text())
    ids = [row["id"] for row in rows]
    labels = [label for label in key if key[label] in ids]
    predictions = {}
    path = Path(__file__).with_name("answers.csv")
    with path.open() as stream:
        for expected, (label, *values) in zip(labels, csv.reader(stream), strict=True):
            assert label == expected
            percentages = [int(value) for value in values]
            assert (
                len(percentages) == 3
                and min(percentages) >= 0
                and sum(percentages) == 100
            )
            uid = key[label]
            predictions[uid] = {
                "id": uid,
                "percentages": percentages,
                "p": [v / 100 for v in percentages],
            }
    prepare.atomic(
        ROOT / "codex_full.jsonl",
        "".join(json.dumps(predictions[uid]) + "\n" for uid in ids),
    )
    return {uid: {"codex_full": predictions[uid]["p"]} for uid in ids}


def main():
    scores = collect_reader(prepare.manifest())
    for arm in INFO:
        name = f"qwen_{arm}"
        records = [
            json.loads(s) for s in (ROOT / f"{name}.jsonl").read_text().splitlines()
        ]
        assert [r["id"] for r in records] == list(scores)
        for row in records:
            p = np.array(row["p"])
            assert p.shape == (3,) and (p >= 0).all() and abs(p.sum() - 1) < 1e-6
            assert 0 < row["valid_mass"] <= 1.00001
            scores[row["id"]][name] = (p / p.sum()).tolist()
        print(
            name, len(records), "min letter mass", min(r["valid_mass"] for r in records)
        )
    prepare.atomic(ROOT / "scores.json", json.dumps(scores, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
