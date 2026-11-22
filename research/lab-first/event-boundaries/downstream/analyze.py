"""Evaluate frozen QA reader with two frames selected by different timing rules."""

import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np


def lines(file):
    if Path(file).exists():
        return [json.loads(v) for v in Path(file).read_text().splitlines()]
    with gzip.open(file + ".gz", "rt") as f:
        return [json.loads(v) for v in f]


def cohort():
    qa = lines("manifest.jsonl")
    for item in qa:
        if "q" in item:
            item["cue"] = cue(item["q"])
    with open("codex.csv") as f:
        rows = list(csv.reader(f))[1:]
    assert len(rows) * 2 == len(qa)
    for i, row in enumerate(rows):
        idx, w, a, v, b = map(int, row)
        assert idx == i + 1
        assert 1 <= w <= 6 and 1 <= v <= 6 and 1 <= a <= 5 and 1 <= b <= 5
        qa[2 * i]["codex"] = w - 1
        qa[2 * i]["direct"] = a - 1
        qa[2 * i + 1]["codex"] = v - 1
        qa[2 * i + 1]["direct"] = b - 1
    predictions = lines("predictions.jsonl")
    lookup = {r["id"]: r for r in predictions}
    assert len(lookup) == len(predictions)
    items = []
    probs = []
    for u, v in zip(qa[::2], qa[1::2], strict=True):
        assert u["video"] == v["video"]
        if u["id"] not in lookup or v["id"] not in lookup:
            continue
        items.extend([u, v])
        probs.extend([lookup[u["id"]], lookup[v["id"]]])
    return items, probs


def cue(q):
    options = re.findall(
        r"\b(start|beginning|initially|initial|end|ending|middle|middle part)\b",
        q.lower(),
    )
    if not options:
        return None
    if options[-1] in ("end", "ending"):
        return 1.0
    if options[-1].startswith("middle"):
        return 0.5
    return 0.0


def rank_features(items, prob):
    rows = np.arange(6)
    location = rows / 5
    features = []
    for v, p in zip(items, prob, strict=True):
        pred = v["codex"]
        target = v["cue"]
        dist = np.zeros(6) if target is None else abs(target - location)
        feat = [
            p["selector"],
            rows == pred,
            abs(pred - rows),
            location,
            location**2,
            p["motion"],
            dist,
        ]
        features.append(np.stack(feat, axis=1))
    return np.stack(features)


def ranker(features, targets, folds):
    from scipy.optimize import minimize
    from scipy.special import log_softmax

    out = np.empty(len(targets), int)
    for f in np.unique(folds):
        train = folds != f
        x = features / np.maximum(features[train].std((0, 1)), 1e-12)
        a = x[train]
        selected = targets[train]
        idx = np.arange(len(a))

        def loss(beta, a=a, idx=idx, selected=selected):
            lp = log_softmax(a @ beta, axis=1)
            err = np.exp(lp)
            err[idx, selected] -= 1
            return -lp[idx, selected].sum() + 0.5 * beta @ beta, (
                err[:, :, None] * a
            ).sum((0, 1)) + beta

        res = minimize(loss, np.zeros(a.shape[2]), jac=True, method="L-BFGS-B")
        assert res.success
        out[~train] = (x[~train] @ res.x).argmax(1)
    return out


def run(refits=0):
    items, prob = cohort()
    n = len(items)
    key = np.array([v["key"] for v in items])
    durations = np.array([p["frames"] / p["fps"] for p in prob])
    start, end = np.array([i["spans"][0] for i in items]).T
    pos = np.array([p["start"] for p in prob])
    diff = np.array([p["motion"] for p in prob])
    windows = np.array([p["windows"] for p in prob])
    row = np.arange(n)
    left = np.abs(pos - start[:, None]).argmin(1)
    center = np.abs(pos + 1.2 - ((start + end) / 2)[:, None]).argmin(1)
    swapped = row ^ 1
    model = np.argmax([p["selector"] for p in prob], axis=1)
    privileged = np.argmax([p["privileged"] for p in prob], axis=1)
    codex = np.array([v["codex"] for v in items])
    direct = np.array([v["direct"] for v in items])
    lexical = np.array([v["cue"] if v["cue"] is not None else 0.5 for v in items])
    policies = {
        "codex": codex,
        "lexical": np.rint(lexical * 5).astype(int),
        "codex_guided": windows[row, :, direct].argmax(1),
        "human_start": left,
        "swapped_start": left[swapped],
        "human_center": center,
        "swapped_center": center[swapped],
        "qwen_selector": model,
        "privileged": privileged,
        "motion": diff.argmax(1),
        "confidence": windows.max(2).argmax(1),
        "hindsight": windows[row, :, key].argmax(1),
    }
    features = rank_features(items, prob)
    folds = (row // 2) % 5
    for k in ["human_start", "human_center", "privileged", "hindsight"]:
        policies["learn_" + k] = ranker(features, policies[k], folds)
    ix = np.random.default_rng(117).integers(0, n // 2, size=(5000, n // 2))

    def summarize(a):
        d = a.reshape(n // 2, 2).mean(1)
        return [d.mean(), *np.quantile(d[ix].mean(1), [0.025, 0.975])]

    def quality(p):
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-5)
        hit = (p.argmax(1) == key).astype(float)
        mass = p[row, key]
        return np.stack([hit, mass, -np.log(np.maximum(mass, 1e-30))])

    result = {k: quality(windows[row, v]) for k, v in policies.items()}
    result["random"] = np.mean([quality(windows[:, j]) for j in range(6)], axis=0)
    for name in ["all", "uniform", "exact_start", "interval", "text"]:
        result[name] = quality(np.array([p[name] for p in prob]))
    result["aggregate"] = quality(windows.mean(1))

    def report(x):
        return {
            k: summarize(a)
            for k, a in zip(["accuracy", "gold_probability", "nll"], x, strict=True)
        }

    compare = {}
    for a in ("human_start", "human_center", "exact_start", "interval"):
        checks = [
            "random",
            "motion",
            "uniform",
            "qwen_selector",
            "privileged",
            "confidence",
            "all",
            "codex",
            "lexical",
            "codex_guided",
        ]
        if a.startswith("human"):
            checks.append("swapped_" + a[6:])
        for b in checks:
            compare[a + "_vs_" + b] = report(result[a] - result[b])
    for name in ("learn_human_start", "learn_human_center"):
        for ref in (
            "learn_privileged",
            "learn_hindsight",
            "codex",
            "qwen_selector",
            "uniform",
        ):
            compare[name + "_vs_" + ref] = report(result[name] - result[ref])
    compare["human_center_vs_human_start"] = report(
        result["human_center"] - result["human_start"]
    )
    training_intervals = {}
    if refits:
        outcomes = (windows.argmax(2) == key[:, None]).astype(float)
        target_names = ["human_start", "human_center", "privileged", "hindsight"]
        gap = {}
        for samples in ix[:refits]:
            # Resample whole videos and retain original fold assignments for all copies.
            subs = (2 * samples[:, None] + np.arange(2)).ravel()
            hits = {"codex": outcomes[subs, codex[subs]].mean()}
            for label in target_names:
                which = ranker(features[subs], policies[label][subs], folds[subs])
                hits["learn_" + label] = outcomes[subs, which].mean()
            for k in ["learn_human_start", "learn_human_center"]:
                for j in ["codex", "learn_privileged", "learn_hindsight"]:
                    gap.setdefault(k + "_vs_" + j, []).append(hits[k] - hits[j])
        training_intervals = {
            k: [compare[k]["accuracy"][0], *np.quantile(v, [0.025, 0.975])]
            for k, v in gap.items()
        }
    localization = {}
    for name, v in policies.items():
        s = pos[row, v]
        e = s + 2.4
        frac = ((s >= start) & (s <= end)).astype(float) + ((e >= start) & (e <= end))
        entry = {
            "images_inside": np.mean(frac / 2),
            "windows_hit": np.mean(frac > 0),
            "same_as_human_start": np.mean(left == v),
            "dist_from_start": np.mean(abs(start - s)),
            "index_histogram": np.bincount(v, minlength=6).tolist(),
        }
        localization[name] = entry
    return {
        "codex_direct": summarize(direct == key),
        "refits": refits,
        "training_intervals": training_intervals,
        "videos": n // 2,
        "questions": n,
        "median_duration": np.median(durations),
        "median_span": np.median(end - start),
        "bootstrap": len(ix),
        "metrics": {k: report(v) for k, v in result.items()},
        "comparisons": compare,
        "localization": localization,
    }


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            run(int(sys.argv[1]) if len(sys.argv) > 1 else 0), indent=2, allow_nan=False
        )
    )
