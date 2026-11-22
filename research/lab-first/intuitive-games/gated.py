"""Score legal and optimal move gates and residual choice among accepted cells."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from board import fit, folds, metrics, predict, read, summarize


def counts(d, mask, goal):
    use = np.flatnonzero(mask)
    if not len(use):
        return {"n": 0}
    accepted = goal[use]
    yes = accepted[np.arange(len(use)), d["y"][use]]
    secs = d["seconds"][use]
    direct = {}
    for k, v in d["probs"].items():
        p = v[use]
        maxed = np.isclose(p, p.max(axis=1, keepdims=True), atol=1e-8, rtol=1e-6)
        direct[k] = float(((maxed & accepted).sum(1) / maxed.sum(1)).mean())
    return {
        "n": len(use),
        "designs": len(np.unique(d["game"][use])),
        "human_pass": int(yes.sum()),
        "timed": int(np.isfinite(secs).sum()),
        "median_s": float(np.nanmedian(secs)),
        "within_5": int((yes & (secs <= 5)).sum()),
        "top_choice": direct,
    }


def transfer(d, valid, mask):
    # Condition every prediction on the same set of optimal or immediate-winning actions.
    yes = valid[np.arange(len(valid)), d["y"]]
    cropped = {**d, "prior": np.where(valid, d["prior"], -1e5)}
    p = d["probs"]["prior"] * valid
    p /= p.sum(1, keepdims=True).clip(1e-20)
    uniform = valid / valid.sum(axis=1, keepdims=True).clip(1)
    ok = mask & yes
    stats = defaultdict(lambda: np.zeros((len(ok), 3)))
    stats["intuitive"] = metrics(p, d["y"])
    stats["uniform"] = metrics(uniform, d["y"])
    cost = []
    rng = np.random.default_rng(8119)
    for train, test, _ in folds(d):
        tr = train[mask[train]]
        te = test[ok[test]]
        if not len(te):
            continue
        for _ in range(10):
            attempt = rng.choice(tr, size=min(128, len(tr)), replace=False)
            purchase = attempt[yes[attempt]]
            cost.append([len(attempt), len(purchase)])
            b = fit(cropped, purchase)
            prior = fit(cropped, purchase, uniform[purchase])
            for k, v in [("human", b), ("pseudo", prior)]:
                guess = predict(cropped, te, v)
                stats[k][te] += metrics(guess, d["y"][te]) / 10
    result = summarize(
        d, np.flatnonzero(ok), stats, {"human": ["intuitive", "uniform", "pseudo"]}
    )
    v = np.array(cost)
    result["cost"] = [v.min(0).tolist(), v.mean(0).tolist(), v.max(0).tolist()]
    return result


def main():
    d = read()
    gates = dict(np.load("gates.npz"))
    novel = d["game"] != 1
    opening = novel & (d["turn"] == 0)
    legal = d["probs"]["uniform"] > 0
    v = {"legal": counts(d, novel, legal), "opening_legal": counts(d, opening, legal)}
    for key, g in gates.items():
        count = g.sum(1)
        marked = novel & (count > 0)
        informative = marked & (count < d["size"])
        multiple = informative & (count > 1)
        v[key] = {
            "all": counts(d, marked, g),
            "opening": counts(d, marked & opening, g),
            "proper": counts(d, informative, g),
            "one": counts(d, informative & (count == 1), g),
            "multi": counts(d, multiple, g),
            "opening_proper": counts(d, informative & opening, g),
            "transfer": transfer(d, g, multiple),
        }
    with gzip.open("states.json.gz") as f:
        rows = json.load(f)
    watch = [a for r in rows if r["game"] != 1 for a in r["watch"]]
    v["watch"] = {
        "n": len(watch),
        "median_response_time": float(np.median([a[-1] for a in watch])),
        "distinct_people": len({a[0] for a in watch}),
    }
    ix = np.flatnonzero(novel & d["has_watch"])
    curves = {}
    for mode in ["first_stored", "random_click", "mode"]:
        values = []
        for j in ix:
            clicks = np.asarray(d["watch"][j])
            if mode == "first_stored":
                hit = (clicks[:, 0] == d["y"][j]).mean()
            elif mode == "random_click":
                hit = (clicks == d["y"][j]).mean()
            else:
                freq = np.eye(100)[clicks].sum(1)
                most = freq == freq.max(1, keepdims=True)
                hit = (most[:, d["y"][j]] / most.sum(1)).mean()
            values.append(hit)
        curves[mode] = np.array(values)
    curves.update({k: metrics(p[ix], d["y"][ix])[:, 2] for k, p in d["probs"].items()})
    v["watch"]["match_live_move"] = {k: float(a.mean()) for k, a in curves.items()}
    Path("gated.json").write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
