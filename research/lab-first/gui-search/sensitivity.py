"""Post-hoc fixed blend and uncertainty for fresh prototype users."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import report
from tree import calibrate, cold, counts, evaluate, frequencies, raw, tree

for key in ["category", "image_fold", "seek_result"]:
    d = pd.read_csv(key + ".csv")
    d = d[d.peer.notna()].copy()
    rng = np.random.default_rng(776)
    shuffled = d.groupby(["category", "cue", "donor"]).peer.transform(
        lambda x, rng=rng: rng.permutation(x)
    )
    d["sham"] = 0.85 * d.auto + 0.15 * shuffled
    d["sham_p"] = 0.85 * d.auto_p + 0.15 * (np.exp(shuffled) <= 2.4)
    d["human"] = 0.85 * d.auto + 0.15 * d.peer
    d["human_p"] = 0.85 * d.auto_p + 0.15 * (np.exp(d.peer) <= 2.4)
    report(d, key + "_blend", ["auto", "human", "sham"])

a = counts(raw[tree & cold])
b = counts(raw[~tree & cold])
p = calibrate(a)
rng = np.random.default_rng(432)
draws = {1: [], 4: []}
for _ in range(2000):
    # First scored task only, so each row in original study is a distinct person.
    # Resample people within each task, then resample tasks. Fixed prior calibration.
    donors = rng.multinomial(a.sum(1), frequencies(a))
    recipients = rng.multinomial(b.sum(1), frequencies(b))
    tasks = rng.integers(10, size=10)
    base = evaluate(p, donors, recipients, 0, 5)
    for k, values in draws.items():
        delta = base - evaluate(p, donors, recipients, k, 5)
        values.append(delta[tasks].mean(axis=0))
out = {
    str(k): np.quantile(v, [0.025, 0.975], axis=0).T.tolist() for k, v in draws.items()
}
Path("fresh_ci.json").write_text(json.dumps(out, indent=2) + "\n")
