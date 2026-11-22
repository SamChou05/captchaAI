"""Review the largest-score glyph under the original thresholded OR policy."""

import numpy as np

from metrics import boot, confusion, forced, gain


def literal(d, readers):
    gt = d["defect"]
    top = d["top"]
    flags = d["flags"]
    base = flags > 0
    rest = flags > 1
    # Since highest score is selected, all remaining flags disappear iff <=1 flag.
    exact = rest | top
    post = (flags[d["owner"]] - d["flag"] + d["y"]) > 0
    random = np.add.reduceat(post, d["starts"]) / d["n"]
    any_good = np.logical_or.reduceat(post == gt[d["owner"]], d["starts"])
    best = np.where(any_good, gt, ~gt)
    outcomes = dict(
        fixed=base, exact=exact, random=random, oracle_location=best, top_only=top
    )
    selected = {"specialist": confusion(top, base)}
    budgets = {}
    for name, p in readers.items():
        a = forced(p, base)
        outcomes[name] = rest | a
        conflict = (a != base) & ~rest
        outcomes[name + "_disagreement_exact"] = np.where(conflict, exact, base)
        budgets[name] = int(conflict.sum())
        selected[name] = dict(
            **confusion(top, a),
            unsure=int((p == 0.5).sum()),
            brier=float(((p - top) ** 2).mean()),
        )
    strata = {
        "all": np.ones(len(gt), bool),
        "no_flag": flags == 0,
        "one_flag": flags == 1,
        "more_flags": rest,
        "short": d["n"] <= 10,
        "medium": (d["n"] >= 11) & (d["n"] <= 25),
        "long": d["n"] > 25,
    }
    groups = {}
    for name, i in strata.items():
        groups[name] = dict(
            n=int(i.sum()),
            top_positive=int(top[i].sum()),
            other_only=int((gt[i] & ~top[i]).sum()),
            methods={k: confusion(gt[i], pr[i], base[i]) for k, pr in outcomes.items()},
        )
    w = boot(d["group"])
    ci = {k: gain(w, gt, p, base) for k, p in outcomes.items() if k != "fixed"}
    return dict(
        top=selected,
        groups=groups,
        disagreement_review_counts=budgets,
        acc_gain_vs_fixed=ci,
    )
