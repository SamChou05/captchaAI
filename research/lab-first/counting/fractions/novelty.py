"""Additional value of the second response after the new rater has supplied A."""

import sys

import numpy as np

from analyze import CUT
from fit import forecast
from results import interval, loss
from trial import join, roles, save, sub


def components(d, regime, observer):
    old = forecast(d, regime, observer, "pass", False)
    full = forecast(d, regime, observer, "both", False)
    r = roles(d)
    target = r["target"]
    before = loss(old, target)
    after = loss(full, target)
    masks = {"all": np.ones(len(old), bool)}
    if len(set(d["kind"])) > 1:
        masks.update({k: d["kind"] == k for k in set(d["kind"])})
        masks["cut"] = np.isin(d["prompt_id"], CUT)
    results = {}
    for k, mask in masks.items():
        accept = r["pass"][mask]
        qa = r["qa"][mask]
        qb = r["qb"][mask]
        fraction = qa != qb
        means = {
            "raw_choices": int(accept.sum()),
            "unique_fraction": float(fraction[accept].mean()),
            "distinct_on_image": int(np.sum((fraction & accept).any(1))),
            "old_a1": int(np.sum(r["pa"][mask] == 1)),
            "skip": int(np.sum(~r["ready"][mask])),
            "old_b_split": int(np.sum((r["pb"][mask] == 0.5) & accept)),
            "switched": float(
                np.mean(((old[mask] > 0.5) != (full[mask] > 0.5)) & accept)
            ),
        }
        for m, v in after.items():
            effect = (v - before[m])[mask]
            means[m] = interval(d["prompt_id"][mask], (effect * accept).mean(1))
            means[m]["conditional"] = effect[accept].mean()
            means[m]["before_pass"] = before[m][mask][accept].mean()
            means[m]["after_pass"] = v[mask][accept].mean()
        results[k] = means
    return results


if __name__ == "__main__":
    out = {}
    for sam, reader in [("all", "qwen"), ("codex", "codex"), ("color", "plus")]:
        d = join("all" if sam == "all" else "codex")
        if sam == "color":
            d = sub(d, d["kind"] == "color")
        out[sam] = {r: components(d, r, reader) for r in ["new", "existing"]}
    save("novelty.json", out, "--check" in sys.argv)
