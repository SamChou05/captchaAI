"""Unblind three complete model-reader packets and combine their preferences."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def read_answers(path):
    responses = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        position, vote = line.split()
        index = int(position)
        if index in responses or vote not in ("A", "B", "T"):
            raise ValueError(f"Invalid response at {path}:{line_number}")
        responses[index] = vote
    if set(responses) != set(range(1, 65)):
        raise ValueError(f"Expected all 64 responses in {path}")
    return responses


def collect(directory):
    key = json.loads((directory / "key.json").read_text())
    answers = {
        reader: read_answers(directory / f"reader{reader}" / "answers.txt")
        for reader in (1, 2, 3)
    }
    results = []
    for pair_id, views in key.items():
        assert [view["reader"] for view in views] == [1, 2, 3]
        votes = []
        for view in views:
            pick = answers[view["reader"]].pop(view["pos"])
            order = {"left": 1, "right": -1}[view["a"]]
            vote = {"A": 1, "B": -1, "T": 0}[pick] * order
            votes.append(vote)
        results.append({"pair_id": pair_id, "winner": median(votes), "votes": votes})
    assert len(results) == 64 and not any(answers.values())
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = collect(args.directory)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("Winners", dict(Counter(r["winner"] for r in rows)))
    print(
        "Three-way disagreements",
        [r["pair_id"] for r in rows if len(set(r["votes"])) == 3],
    )
