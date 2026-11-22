"""Sensitivity to the expert assigned the role of test listener in the published panels."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import panels


def initial_panel(h, donors, model):
    # Reproduce the donor-panel analysis on cases rated by someone in each panel.
    valid = h >= 0
    src = np.isin(np.arange(6), donors)
    ok = valid[:, src].any(1) & valid[:, ~src].any(1)
    original = h[ok]
    h = original[:, src]
    y = original[:, ~src]
    n = (h >= 0).sum(1)
    draws = np.maximum(n * (n - 1), 1)
    a = (h > 0).sum(1)
    b = (h == 0).sum(1)
    pos = a * (a - 1) / draws
    neg = b * (b - 1) / draws
    rate = (y > 0).sum(1) / (y >= 0).sum(1)
    hits = pos * rate + neg * (1 - rate)
    auto = pos * model[ok] + neg * (1 - model[ok])
    sig = panels(original)
    counts = {}
    for label in sorted(set(sig)):
        ii = sig == label
        accepted = (pos[ii] + neg[ii]).sum()
        if accepted:
            counts[label] = [int(ii.sum()), accepted, hits[ii].sum(), auto[ii].sum()]
    acc = (pos + neg).sum()
    return {
        "eligible": int(ok.sum()),
        "keys": acc,
        "human": hits.sum() / acc if acc else None,
        "learned": auto.sum() / acc if acc else None,
        "sig": counts,
    }


def possible_roles(h, model, observed_pairs):
    # An alternative hypothesis is one fixed order within each recorded expert set.
    # Enumerate all possible panel roles. Every key from a row with no third may
    # score anywhere from zero to one. These assumptions are sensitivity checks.
    sig = panels(h)
    combined = np.zeros((1, 4))
    for label in sorted(set(sig)):
        ix = sig == label
        people = np.flatnonzero(h[ix][0] >= 0)
        votes = h[ix] > 0
        which = model[ix]
        opts = []
        for a, b in combinations(people, 2):
            if observed_pairs and (a, b) not in observed_pairs:
                continue
            keep = votes[:, a] == votes[:, b]
            wins = (keep & (votes[:, a] == which)).sum()
            for c in sorted(set(people) - {a, b}) or [None]:
                m = keep.sum()
                if c is None:
                    lo, hi = 0, m
                else:
                    lo = hi = (keep & (votes[:, a] == votes[:, c])).sum()
                opts.append([lo, hi, wins, m])
        combined = (combined[:, None] + np.array(opts)[None]).reshape(-1, 4)
    lo, hi, wins, n = combined.T
    return {
        "orders": len(n),
        "human_range": [(lo / n).min(), (hi / n).max()],
        "human_minus_learned": [((lo - wins) / n).min(), ((hi - wins) / n).max()],
    }


def run():
    d = dict(np.load("evidence.npz"))
    h = d["human"][d["index3"]]
    model = d["3_learned"]
    primary = initial_panel(h, [0, 1, 2], model)
    splits = {}
    for donors in combinations(range(6), 3):
        stats = initial_panel(h, donors, model)
        stats.pop("sig")
        splits["".join(str(v + 1) for v in donors)] = stats
    key = "124"
    all_votes = d["human"][panels(d["human"]) == key]
    diag = {}
    for cohort, v in [("all", all_votes), ("short", h[panels(h) == key])]:
        stats = {}
        for a, b, c in [(0, 1, 3), (0, 3, 1), (1, 3, 0)]:
            ok = (v[:, a] > 0) == (v[:, b] > 0)
            match = (v[:, a] > 0) == (v[:, c] > 0)
            stats[f"{a + 1}{b + 1}_vs_{c + 1}"] = {
                "keys": int(ok.sum()),
                "matches": int((ok & match).sum()),
            }
        diag[cohort] = stats
    two = {tuple(np.flatnonzero(v >= 0)) for v in d["human"] if np.sum(v >= 0) == 2}
    return {
        "original_split": primary,
        "rotations": splits,
        "panel_124": diag,
        "fixed_role_per_panel": possible_roles(h, model, None),
        "fixed_role_observed_pairs": possible_roles(h, model, two),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
