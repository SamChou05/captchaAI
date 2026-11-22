"""Audit response structure, transitivity and whether arena votes repeat the same pairs."""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from dataset import MODELS


def sign(x):
    return np.sign(x).astype(int)


def audit():
    data = json.loads(Path("all_labels.json").read_text())
    panel = json.loads(Path("panel.json").read_text())

    def inspect(rows):
        patterns = np.array([r["human"] for r in rows])
        indices = list(itertools.combinations(range(4), 2))
        powers = {}
        for levels in (1, 2, 3, 4):
            candidate = np.array(list(itertools.product(range(levels), repeat=4)))
            preferences = np.stack(
                [np.sign(candidate[:, i] - candidate[:, j]) for i, j in indices], axis=1
            )
            expected = np.sign(patterns - 0.5)
            match = (
                (
                    (expected[:, None, :] == preferences[None, :, :])
                    | (patterns[:, None, :] < 0)
                )
                .all(axis=2)
                .any(axis=1)
            )
            powers[levels] = int(match.sum())
        totals = np.array([np.eye(4) for _ in rows]) * 0.5
        for k, (i, j) in enumerate(indices):
            totals[:, i, j] = patterns[:, k]
            totals[:, j, i] = np.where(patterns[:, k] >= 0, 1 - patterns[:, k], -1)
        cycle = 0
        for m in totals:
            if any(
                m[i, j] == m[j, k] == m[k, i] == 1
                for i, j, k in itertools.permutations(range(4), 3)
            ):
                cycle += 1
        result = {
            "sets": len(rows),
            "response_counts": dict(Counter(patterns.flatten().tolist())),
            "sets_compatible_with_at_most_k_rating_levels": powers,
            "sets_with_strict_cycle": cycle,
            "distinct_patterns": len(set(tuple(x) for x in patterns)),
        }
        result["mean_win"] = {
            name: float(
                np.mean(
                    totals[:, i, :][
                        (totals[:, i, :] >= 0) & (np.arange(4) != i)[None, :]
                    ]
                )
            )
            for i, name in enumerate(MODELS)
        }
        return result

    assert len(data) == 297 and len(panel) == 99
    lookup = {(r["case"], r["seed"]): r["human"] for r in data}
    for r in panel:
        assert r["human"] == lookup[(r["case"], r["seed"])]
    result = {"all": inspect(data), "panel": inspect(panel)}
    arena = json.loads(Path("arena_pairs.json").read_text())
    result["arena_total"] = len(arena)
    result["arena_exact_models"] = sum(a[0] in MODELS and a[1] in MODELS for a in arena)
    result["unique_panel_files"] = len({x["sha256"] for r in panel for x in r["clips"]})
    return result


if __name__ == "__main__":
    v = audit()
    print(v)
    Path("audit.json").write_text(json.dumps(v, indent=2) + "\n")
