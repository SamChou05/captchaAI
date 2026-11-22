"""Check the release decision implied by RClicks Table 12's first-mask IoUs."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

DATASETS = ["GrabCut", "Berkeley", "DAVIS", "COCO", "TETRIS"]
FIELDS = ["human", "learned", "center"]


def analyze(rows):
    truth = np.array([float(r["human"]) for r in rows])
    pairs = np.array(list(itertools.combinations(range(len(rows)), 2)))
    a, b = pairs.T
    best = truth.max()
    records = {}
    for field in FIELDS:
        score = np.array([float(r[field]) for r in rows])
        winner = score.argmax()
        regret = (
            np.abs(truth[a] - truth[b])
            - np.sign(score[a] - score[b]) * (truth[a] - truth[b])
        ) / 2
        records[field] = {
            "picked": rows[winner]["config"],
            "winner_real": truth[winner],
            "winner_regret": best - truth[winner],
            "mae": np.abs(score - truth).mean(),
            "rank_correlation": float(spearmanr(score, truth).statistic),
            "pair_regret": regret.mean(),
            "max_abs_error": np.abs(score - truth).max(),
        }
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "csv", nargs="?", type=Path, default=Path(__file__).with_suffix(".csv")
    )
    opt = ap.parse_args()
    with opt.csv.open() as file:
        data = list(csv.DictReader(file))
    assert len(data) == 165
    print(
        json.dumps(
            {
                key: analyze([r for r in data if r["dataset"] == key])
                for key in DATASETS
            },
            indent=2,
        )
    )
