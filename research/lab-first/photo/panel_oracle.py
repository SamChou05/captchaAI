"""Within-panel correlations, with held-out people but previously seen photo identities."""

import json
from pathlib import Path

import numpy as np

from panel import events
from panel_data import source
from summarize import acc, report


def run():
    d, test, non, valid = source()
    u, q, t, refs, y, donor = events(d, test, "same")
    refs = refs[:, 0]
    y = y[:, 0]
    # Include everyone who saw both standardised pairs, regardless of
    # presentation order, excluding the target person's entire fold.
    items = d["pair"][test, :16]
    label = d["label"][test, :16]
    keys = np.unique(items)
    val = {
        key: np.array(
            [
                v[i == key].item() if np.any(i == key) else -1
                for i, v in zip(items, label)
            ]
        )
        for key in keys
    }
    priors = []
    conditionals = []
    for person, i, j, r in zip(u, refs, q, y):
        ok = (test % 5 != person % 5) & (val[j] >= 0)
        prior = (1 + val[j][ok].sum()) / (ok.sum() + 2)
        cond = ok & (val[i] == r)
        posterior = (prior * 12 + val[j][cond].sum()) / (cond.sum() + 12)
        priors.append(prior)
        conditionals.append(posterior)
    p = np.stack([priors, conditionals, y], axis=1)
    stats = report(
        acc(p, t[:, None]),
        (p - t[:, None]) ** 2,
        u,
        d["g"][q],
        d["g"][refs],
        ["marginal", "linked", "copy"],
        [("linked", "marginal"), ("copy", "marginal")],
    )
    profiles = {}
    for style in set(d["style"][q]):
        i, j = np.unique(q[d["style"][q] == style])
        a = val[i]
        b = val[j]
        ok = (a >= 0) & (b >= 0)
        a = a[ok]
        b = b[ok]
        ids = np.load("cache/descriptors.npz")["ids"]
        targets = [ids[d["table"][idx, 1]] for idx in (i, j)]
        matrix = np.bincount(a * 2 + b, minlength=4).reshape(2, 2)
        profiles[str(style)] = dict(
            images=targets,
            n=len(a),
            table=matrix.tolist(),
            correlation=float(np.corrcoef(a, b)[0, 1]),
        )
    stats["joint"] = profiles
    Path("results/panel_oracle.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["methods"], profiles)


if __name__ == "__main__":
    run()
