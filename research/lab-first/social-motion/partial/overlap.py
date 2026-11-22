"""Check whether a gap on one model's errors persists for another blind judge."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen import rate, records, resample, roles


def calculate(rows, condition):
    n = len(rows)
    models = (
        "ensemble",
        "historical_contrastive",
        "synthetic_contrastive",
        "pose",
        "auto",
        "vision",
    )
    mass = np.zeros(n)
    human = np.zeros(n)
    guesses = {k: np.zeros(n) for k in models}
    for i, r in enumerate(rows):
        slots = list(roles(r, 2))
        for refs, v, _ in slots:
            accepted = refs > 0
            if accepted.sum() != 2:
                continue
            if condition and accepted[np.argmax(r["probs"][condition])]:
                continue
            mass[i] += 1 / len(slots)
            human[i] += accepted[v["choice"]] / len(slots)
            for m in models:
                guesses[m][i] += accepted[np.argmax(r["probs"][m])] / len(slots)
    w = resample(rows)
    return {
        "fraction_of_all": mass.mean(),
        "human": rate(human, mass, w),
        "pass": {k: rate(x, mass, w) for k, x in guesses.items()},
        "human_minus": {k: rate(human - x, mass, w) for k, x in guesses.items()},
    }


if __name__ == "__main__":
    rows = [r for r in records() if len(r["votes"]) >= 4]
    print(
        json.dumps(
            {
                c or "all": calculate(rows, c)
                for c in ("", "ensemble", "historical_contrastive")
            },
            indent=2,
        )
    )
