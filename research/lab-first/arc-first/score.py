"""Would short human probes improve first-level benchmark scoring?"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from controls import features
from forecast import DRAWS, contrast, design, effort, predict, read

CAP = 1.15


def scores(logmedian, counts):
    return np.minimum((np.expm1(np.maximum(logmedian, 0))[:, None] / counts) ** 2, CAP)


def run(original, traces, meta, readers, cohort):
    games, xx, y = design(original, traces, cohort, False)
    assert len(games) == 24 and np.isfinite(y).all()
    fold = np.repeat(np.arange(len(games)), DRAWS)
    board, full, _, direct = features(games, meta, readers, traces)
    auto = xx["auto"]
    composite = np.column_stack((auto, board, full, direct))
    arms = {"auto": auto, "composite": composite}
    for n in (1, 3):
        arms[f"composite_human{n}"] = np.column_stack(
            (composite, xx[f"human{n}_one"][:, -4:])
        )
    arms["composite_full3"] = np.column_stack(
        (composite, xx["human3_full"][:, auto.shape[1] :])
    )
    counts = np.array(
        [
            [effort(r) for r in traces if r["game"] == g and not r["human"]]
            for g in games
        ]
    )
    counts = np.repeat(counts, DRAWS, axis=0)
    assert counts.shape == (DRAWS * len(games), 10) and np.all(counts > 0)
    target = scores(y[:, 0], counts)
    forecasts = {k: predict(v, y, fold)[:, 0] for k, v in arms.items()}
    observed = xx["human3_full"][:, -3]
    forecasts["raw_full3"] = np.where(
        np.isfinite(observed), observed, forecasts["composite"]
    )
    pred = {k: scores(v, counts) for k, v in forecasts.items()}
    pred["all_clears_get_cap"] = CAP * np.isfinite(counts)
    errors = {
        k: np.abs(v - target).reshape(len(games), -1).mean(axis=1)
        for k, v in pred.items()
    }
    draws = np.random.default_rng(4516).integers(len(games), size=(5000, len(games)))
    return {
        "fraction_capped": float((target == CAP).mean()),
        "mae": {k: v.mean() for k, v in errors.items()},
        "change_vs_composite_and_ci": {
            k: contrast(v - errors["composite"], draws)
            for k, v in errors.items()
            if k != "composite"
        },
    }


if __name__ == "__main__":
    original = [
        json.loads(s)
        for s in (HERE / "baseline" / "original.jsonl").read_text().splitlines()
    ]
    traces = read(HERE / "prefixes.jsonl.gz")
    meta = json.loads((HERE / "board_info.json").read_text())
    readers = [json.loads((HERE / f"reader{i}.json").read_text()) for i in (1, 2)]
    result = {
        c: run(original, traces, meta, readers, c) for c in ("original", "think_aloud")
    }
    print(json.dumps(result, indent=2, allow_nan=False))
