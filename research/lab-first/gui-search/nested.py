"""Learn how strongly to blend one person's duration on training domains only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import data, report, timing_model

d, x = data()
outer = pd.read_csv("category.csv")
assert np.all(d.pid == outer.pid) and np.all(d.img_name == outer.img_name)
labels = d[["log", "fast"]].to_numpy()
peer = np.column_stack((d.peer, np.exp(d.peer) <= 2.4))
weights = {}
rng = np.random.default_rng(676)
sham = (
    d[d.peer.notna()]
    .groupby(["category", "cue", "donor"])
    .peer.transform(lambda x: rng.permutation(x))
    .reindex(d.index)
)
sham = np.column_stack((sham, np.exp(sham) <= 2.4))
for half in (0, 1):
    inner = {}
    for domain in d.category.unique():
        train = (d.category == domain) & (d.person_fold != half)
        model = timing_model(x[train], labels[train], d.loc[train, "w"])
        inner[domain] = model.predict(x, thread_count=3)
    for domain in d.category.unique():
        a, b = [x for x in d.category.unique() if x != domain]
        pred = np.where((d.category == a).to_numpy()[:, None], inner[b], inner[a])
        valid = (d.category != domain) & (d.person_fold != half) & d.peer.notna()
        dx = peer[valid] - pred[valid]
        dy = labels[valid] - pred[valid]
        subset = d[valid]
        w = (
            1
            / subset.groupby(["img_name", "tgt_id", "cue"])
            .pid.transform("size")
            .to_numpy()[:, None]
        )
        alpha = np.clip(np.sum(w * dx * dy, axis=0) / np.sum(w * dx * dx, axis=0), 0, 1)
        weights[str(half) + "_" + domain] = alpha.tolist()
        test = (d.category == domain) & (d.person_fold == half) & d.peer.notna()
        base = outer.loc[test, ["auto", "auto_p"]].to_numpy()
        for name, source in [("human", peer), ("sham", sham)]:
            outer.loc[test, [name, name + "_p"]] = (1 - alpha) * base + alpha * source[
                test
            ]
Path("weights.json").write_text(json.dumps(weights, indent=2) + "\n")
report(outer, "nested", ["auto", "human", "sham"])
