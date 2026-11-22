"""Compare distributing 180 taps and polling many viewers per uncertain clip."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct import fit_predict
from helpers import DRAWS, SCALE, boot_mean, draw_boot, measure, probes


def simulate(d):
    x = d["ratings"]
    samples, target, p = probes(d, num=18)
    counts = d["counts"]
    n = len(counts)
    forecasts = {}
    base = np.zeros((1, n))
    rng = np.random.default_rng(274)
    random = rng.random((DRAWS, n))
    for budget in [1, 3, 6, 9, 18]:
        all_clips = np.zeros((DRAWS, n))
        focus = np.zeros_like(all_clips)
        diffuse = np.zeros_like(all_clips)
        for f in np.unique(d["folds"]):
            train = d["folds"] != f
            cols = np.flatnonzero(~train)
            y = fit_predict(x, counts, train, None, None)
            base[:, ~train] = y
            with_vote = fit_predict(x, counts, train, samples[:, :, :budget], SCALE)
            all_clips[:, ~train] = with_vote
            # Exact same total number of taps in each fold.
            m = len(cols) // budget
            assert len(cols) % budget == 0
            focus_score = np.abs(y[0] - np.median(y))
            ix = np.zeros(len(focus_score), dtype=bool)
            ix[np.argsort(focus_score)[:m]] = True
            focus[:, cols] = np.where(ix, with_vote, y)
            ix = np.argsort(np.argsort(random[:, cols], axis=1), axis=1) < m
            diffuse[:, cols] = np.where(ix, with_vote, y)
        forecasts["all" + str(budget)] = all_clips
        forecasts["raw" + str(budget)] = samples[:, :, :budget].mean(2)
        if budget > 1:
            forecasts["near" + str(budget)] = focus
            forecasts["random" + str(budget)] = diffuse
    forecasts["base"] = base
    return forecasts, target, p


def analyze(d, boot):
    preds, target, p = simulate(d)
    out = {key: measure(d, v, target, p) for key, v in preds.items()}
    if boot:
        weights = draw_boot(d, boot)
        b = boot_mean(d, preds["base"], target, weights)
        for k in ["all1", "all9", "all18", "near3", "near9", "near18"]:
            est = boot_mean(d, preds[k], target, weights)
            out[k]["gain_interval"] = np.percentile(est - b, [2.5, 97.5]).tolist()
    return out


if __name__ == "__main__":
    num = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(json.dumps(analyze(dict(np.load(sys.argv[1])), num), indent=2))
