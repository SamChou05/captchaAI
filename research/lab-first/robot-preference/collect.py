"""Collect retrained scores and rollouts into a local replay file."""

import json
from pathlib import Path

import numpy as np


def main():
    with np.load(Path(__file__).with_name("evidence.npz")) as f:
        original = dict(f)
    updated = dict(original)
    for key in original:
        if not key.startswith("success__"):
            continue
        name = key.split("__")[1]
        outcomes = []
        steps = []
        scores = []
        for seed in range(7101, 7106):
            path = Path("rollouts") / f"{name}_{seed}.jsonl"
            rows = sorted(
                map(json.loads, path.read_text().splitlines()), key=lambda r: r["seed"]
            )
            assert [t["seed"] for t in rows] == list(range(420001, 420025))
            assert np.array_equal(
                [t["initial"] for t in rows], original["reset_hashes"]
            )
            outcomes.append([r["success"] for r in rows])
            steps.append([r["steps"] for r in rows])
            if "reward__" + name in original:
                with np.load(f"trained/{name}_{seed}.npz") as model:
                    scores.append(model["pred"])
        updated[key] = np.array(outcomes)
        updated["steps__" + name] = np.array(steps)
        if scores:
            updated["reward__" + name] = np.stack(scores)
    np.savez_compressed("retrained.npz", **updated)


if __name__ == "__main__":
    main()
