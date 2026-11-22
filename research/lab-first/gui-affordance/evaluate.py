"""Calibrate held-out tappability scores and evaluate one additional rating exactly."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from train import ROOT, VIS, key, read

VOTE = np.array([0.0, 1.0])
SEED = 6205


def hash_id(text):
    return int(hashlib.sha256(("tapstudy.1." + text).encode()).hexdigest(), 16)


def load():
    items = read(ROOT / "items.jsonl")
    data = {k: np.array([r[k] for r in items]) for k in items[0]}
    keys = np.array([key(r) for r in items])
    data["keys"] = keys
    data["n"] = data["raters_marked_tappable"]
    data["m"] = data["n"] / 5
    data["c"] = data["clickable"]
    data["fold"] = np.array([hash_id(a) % 5 for a in data["app"]])
    for k in ["hierarchy", "dino", "qwen"]:
        path = ROOT / (k + ".npz")
        if not path.exists():
            continue
        with np.load(path) as src:
            assert np.array_equal(src["keys"], keys)
            data.update({name: src[name] for name in src if name != "keys"})
    answers = VIS / "blind/answers.csv"
    if answers.exists():
        with answers.open() as f:
            rows = list(csv.reader(f))
        if len(rows) == 80:
            probs = {
                (int(sheet), col): int(p) / 100
                for sheet, *ps in rows
                for col, p in enumerate(ps, 1)
            }
            by_id = {
                r["key"]: probs[r["sheet"], r["column"]]
                for r in read(VIS / "blind_key.jsonl")
            }
            data["codex"] = np.array([by_id.get(k, np.nan) for k in keys])
    return data


def take(data, mask):
    return {k: v[mask] for k, v in data.items()}


def features(d, names):
    cols = [np.ones_like(d["m"])]
    for name in names:
        p = d[name].astype(float)
        cols.append(p if name == "c" else logit(np.clip(p, 0.02, 0.98)))
    return np.column_stack(cols)


def fit(x, y, weights=None):
    # Logistic calibration to fractional panel targets with a common unit
    # penalty, unpenalized intercept. Small design matrices allow Newton steps.
    w = np.ones(len(y)) if weights is None else weights
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    beta = np.zeros(x.shape[1])
    for i in range(20):
        p = expit(x @ beta)
        h = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
        delta = np.linalg.solve(h, x.T @ (w * (y - p)) - penalty @ beta)
        beta += delta
        if np.max(np.abs(delta)) < 1e-8:
            break
    assert np.isfinite(beta).all()
    return beta


def predict(d, names, cal):
    x = features(d, names)
    m = d["m"]
    beta = fit(x[cal], m[cal])
    p = expit(x @ beta)
    # Own validation app never contributes to its fitted probability, since
    # validation residuals determine the weight given to the additional vote.
    for f in np.unique(d["fold"][cal]):
        held = cal & (d["fold"] == f)
        train = cal & ~held
        p[held] = expit(x[held] @ fit(x[train], m[train]))
    return p


def vote_process(d, p, kind):
    m = d["m"]
    if kind == "human":
        initial = m
        truth = np.clip((d["n"][:, None] - VOTE) / 4, 0, 1)
    else:
        truth = np.broadcast_to(m[:, None], (m.size, 2))
        if kind == "synthetic":
            initial = p
        elif kind == "wrong":
            initial = np.empty(len(m))
            for split in np.unique(d["split"]):
                for flag in [0, 1]:
                    group = np.flatnonzero((d["split"] == split) & (d["c"] == flag))
                    order = sorted(group, key=lambda i: hash_id(d["keys"][i]))
                    assert len(order) > 1
                    initial[order] = np.roll(m[order], 1)
        else:
            raise ValueError(kind)
    return np.column_stack([1 - initial, initial]), truth


def weight(d, p, cal, kind):
    probs, truth = vote_process(d, p, kind)
    step = VOTE - p[cal, None]
    resid = truth[cal] - p[cal, None]
    return float(
        np.clip((probs[cal] * resid * step).sum() / (probs[cal] * step**2).sum(), 0, 1)
    )


def branches(d, p, w, kind):
    probs, truth = vote_process(d, p, kind)
    after = (1 - w) * p[:, None] + w * VOTE
    return probs, truth, after


def loss(m, p):
    return {
        "brier": m * (1 - p) ** 2 + (1 - m) * p**2,
        "accuracy": np.where(p >= 0.5, m, 1 - m),
    }


def extra_loss(d, p, w, kind):
    prob, truth, after = branches(d, p, w, kind)
    return {k: (prob * v).sum(axis=1) for k, v in loss(truth, after).items()}


class Clusters:
    def __init__(self, groups):
        names, self.group = np.unique(groups, return_inverse=True)
        self.n = len(names)
        assert self.n > 0
        rng = np.random.default_rng(SEED)
        self.weights = rng.multinomial(self.n, [1 / self.n] * self.n, size=5000).astype(
            float
        )
        self.weights /= np.expand_dims(self.weights @ np.bincount(self.group), 1)

    def interval(self, values):
        sim = self.weights @ np.bincount(self.group, weights=values)
        return {
            "point": float(np.mean(values)),
            "ci95": np.quantile(sim, [0.025, 0.975]).tolist(),
        }


def stats(d, p):
    return {k: float(np.mean(v)) for k, v in loss(d["m"], p).items()} | {
        "majority_auc": float(roc_auc_score(d["n"] >= 3, p)),
        "majority_correct": int(np.sum((p >= 0.5) == (d["n"] >= 3))),
        "n": len(p),
    }


def accuracy(d, p, w, kind="human", mask=None):
    if mask is None:
        mask = np.ones(len(p), bool)
    cluster = Clusters(d["app"][mask])
    before = loss(d["m"], p)
    after = extra_loss(d, p, w, kind)
    out = {"n": int(mask.sum()), "apps": cluster.n, "weight": w}
    for k in before:
        a, b = before[k][mask], after[k][mask]
        out[k] = {
            "before": a.mean(),
            "after": b.mean(),
            "delta": cluster.interval(b - a),
        }
        if k == "accuracy" and kind == "human":
            out[k]["ordered_pairs"] = [int(np.rint(20 * v.sum())) for v in (a, b)]
    return out


def mismatch(c, m):
    return np.where(c, 1 - m, m)


def triage_rows(d, p, w, kind, category, flag="c"):
    c = d[flag]
    prob, truth, after = branches(d, p, w, kind)
    baseline = mismatch(c, p)
    observed = mismatch(c, d["m"])
    scores = mismatch(c[:, None], after)
    unseen = mismatch(c[:, None], truth)
    groups = defaultdict(list)
    for i, (screen, v) in enumerate(zip(d["img_id"], c, strict=True)):
        if category == "either" or (category == "clickable") == v:
            groups[screen].append(i)
    result = []
    for screen, indices in groups.items():
        if len(indices) < 2:
            continue
        i, j = sorted(
            indices, key=lambda idx: (-baseline[idx], hash_id(d["keys"][idx]))
        )[:2]
        switch = scores[i] < baseline[j]
        old = float(prob[i] @ unseen[i])
        new = float(prob[i] @ np.where(switch, observed[j], unseen[i]))
        result.append(
            {
                "screen": screen,
                "app": d["app"][i],
                "candidates": len(indices),
                "leader": d["keys"][i],
                "runner_up": d["keys"][j],
                "leader_pred": float(baseline[i]),
                "runner_pred": float(baseline[j]),
                "n_leader": int(d["n"][i]),
                "n_runner": int(d["n"][j]),
                "change_on": [bool(x) for x in switch],
                "flips": float(prob[i] @ switch),
                "baseline": old,
                "assisted": new,
                "random": float(observed[indices].mean()),
            }
        )
    return result


def triage(d, p, w, kind="human", flag="c", store=False):
    result = {}
    for cat in ["clickable", "static", "either"]:
        records = triage_rows(d, p, w, kind, cat, flag)
        if store:
            (ROOT / ("triage_" + cat + ".jsonl")).write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )
        if not records:
            continue
        clusters = Clusters([r["app"] for r in records])
        result[cat] = {
            "screens": len(records),
            "apps": clusters.n,
            **{
                k: float(np.mean([r[k] for r in records]))
                for k in ["baseline", "assisted", "flips", "random"]
            },
            "delta": clusters.interval(
                np.array([r["assisted"] - r["baseline"] for r in records])
            ),
        }
    return result


def source(d):
    counts = {}
    for typ, flag in [
        ("self", d["c"]),
        ("inherited", d["c"] | d["ancestor_clickable"]),
    ]:
        counts[typ] = {}
        for name, condition in [("clickable", flag), ("static", ~flag)]:
            n = d["n"][condition]
            counts[typ][name] = {
                "vote_counts": np.bincount(n, minlength=6).tolist(),
                "n": len(n),
                "majority_mismatch": int(np.sum((n >= 3) != (name == "clickable"))),
                "per_rater_mismatch": float(
                    mismatch(name == "clickable", n / 5).mean()
                ),
            }
    return counts


def examine(data, stack, codex=False, store=False):
    mask = np.logical_and.reduce([np.isfinite(data[k]) for k in stack])
    d = take(data, mask)
    cal = d["split"] == ("train" if codex else "eval")
    test = d["split"] == "test"
    held = take(d, test)
    held["effective"] = held["c"] | held["ancestor_clickable"]
    report = {
        "counts": dict(Counter(d["split"])),
        "stack": stack,
        "individual": {},
        "overall": {},
    }
    for name in stack:
        report["individual"][name] = stats(
            held, np.clip(held[name].astype(float), 0, 1)
        )
        report["individual"][name + "_cal"] = stats(held, predict(d, [name], cal)[test])
    p = predict(d, stack, cal)
    report["baseline"] = stats(held, p[test])
    for kind in ["human", "wrong", "synthetic"]:
        w = weight(d, p, cal, kind)
        report["overall"][kind] = accuracy(held, p[test], w, kind)
    w = report["overall"]["human"]["weight"]
    report["clickable"] = accuracy(held, p[test], w, mask=held["c"])
    report["static"] = accuracy(held, p[test], w, mask=~held["c"])
    report["triage"] = triage(held, p[test], w, store=store)
    report["triage_inherited"] = triage(held, p[test], w, flag="effective")
    if "activity_package" in data:
        clean = ~np.isin(
            held["activity_package"], data["activity_package"][data["split"] != "test"]
        )
        report["fresh_activity"] = accuracy(held, p[test], w, mask=clean)
        report["triage_fresh_activity"] = triage(take(held, clean), p[test][clean], w)
    report["one_vote_alone"] = accuracy(held, p[test], 1.0)
    return report


def run(check):
    d = load()
    report = {"source": source(d), "test_source": source(take(d, d["split"] == "test"))}
    names = ["c", "hierarchy"]
    report["hierarchy"] = examine(d, names.copy())
    if "dino" in d:
        names.append("dino")
        report["image"] = examine(d, names.copy())
    if "qwen" in d:
        names.extend(["qwen", "qwen_raw"])
        report["modern"] = examine(d, names.copy(), store=True)
    if "codex" in d:
        report["blind"] = examine(d, [*names, "codex"], codex=True)
    path = ROOT / "results.json"
    if check:
        assert json.loads(path.read_text()) == report
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    for k, r in report.items():
        if "baseline" not in r:
            continue
        h = r["overall"]["human"]
        print(
            k,
            h["n"],
            r["baseline"]["majority_auc"],
            h["weight"],
            h["brier"],
            r["triage"]["clickable"]["delta"],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    run(ap.parse_args().check)
