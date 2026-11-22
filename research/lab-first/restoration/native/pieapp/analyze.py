"""One paid vote vs a different archived voter on PieAPP restoration pairs."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

DATA = Path("PieAPP_dataset_CVPR_2018")
VOTE = np.array([-1.0, 1.0])
SEED = 420084


def method(s):
    return re.sub(r"^distort_\d+_|_\d+\.png$", "", s)


def restore(s):
    return any(k in s.lower() for k in ("superres", "deblur", "denois"))


def get_pairs():
    pairs = []
    for f in sorted((DATA / "labels/test").glob("ref_*_pairwise_labels.csv")):
        with f.open() as file:
            rows = csv.reader(file)
            next(rows)
            for ref, a, b, votes in rows:
                if restore(a) and restore(b):
                    pairs.append((ref, a, b, float(votes)))
    assert len(pairs) == 768
    assert len({(r, *sorted([a, b])) for r, a, b, p in pairs}) == len(pairs)
    return pairs


def get_data(fields, pairs):
    images = sorted({i for r, a, b, p in pairs for i in [a, b]})
    scores = {i: [] for i in images}
    columns = []
    for f in fields:
        with Path(f"features_{f}.csv").open() as file:
            reader = csv.reader(file)
            columns.extend(next(reader)[1:])
            d = {r[0]: list(map(float, r[1:])) for r in reader}
        for k in images:
            scores[k].extend(d[k])
    types = sorted({method(i) for i in images})
    # Relative and absolute strengths of each full-reference error; algorithm
    # names conditional on model being known in a lab comparison.
    vals = {}
    for img, metrics in scores.items():
        arr = np.array(metrics)
        vals[img] = np.r_[
            arr, np.log(np.maximum(1e-6, arr)), [method(img) == m for m in types]
        ]
    X = np.vstack([vals[b] - vals[a] for r, a, b, p in pairs])
    assert np.isfinite(X).all()
    return X, columns


def get_counts(pairs, minimum=False):
    denoms = []
    yes = []
    is_exact = []
    for _, _, _, p in pairs:
        possible = [n for n in range(2, 41) if abs(round(n * p) / n - p) < 0.000500001]
        n = possible[0] if minimum else possible[-1]
        denoms.append(n)
        yes.append(round(n * p))
        is_exact.append(len(possible) == 1 or p in (0, 1))
    return np.array(yes), np.array(denoms), np.array(is_exact)


def vote_distribution(k, n):
    # Branches are observed first vote 0, 1. Ignore target on impossible branches.
    p = k / n
    w = np.column_stack([1 - p, p])
    target = np.clip((k[:, None] - np.array([0, 1])) / (n[:, None] - 1), 0, 1)
    assert np.allclose(np.sum(w * target, axis=1), p)
    return w, target


def fit(X, w, y, add_vote):
    # Minimize expected cross-entropy over two distinct random votes per pair.
    # Penalize each coefficient by beta^2/2 on sum of pairwise losses.
    num = X.shape[-1]
    a = np.broadcast_to(X[:, None, :], (len(X), 2, num))
    if add_vote:
        v = np.broadcast_to(VOTE, (len(X), 2))
        a = np.concatenate([a, v[:, :, None]], axis=-1)
    x = np.ascontiguousarray(a.reshape(-1, a.shape[-1]))
    wt = w.flatten()
    target = y.flatten()

    def objective(beta):
        logits = x @ beta
        loss = wt @ (np.logaddexp(0, logits) - target * logits) + beta @ beta / 2
        grad = x.T @ (wt * (expit(logits) - target)) + beta
        return loss, grad

    result = minimize(
        objective,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-12},
    )
    assert result.success, result
    return result.x[:num], result.x[-1] if add_vote else 0


def predict(X, fold, w, y, add_vote, eligible=True):
    pred = np.zeros_like(w)
    for i in np.unique(fold):
        test = fold == i
        train = ~test & eligible
        scale = np.sqrt(np.mean(X[train] ** 2, axis=0))
        scale[scale == 0] = 1
        beta, shift = fit(X[train] / scale, w[train], y[train], add_vote)
        value = ((X[test] / scale) @ beta)[:, None] + shift * VOTE
        pred[test] = expit(value)
    return pred


def metric(pred, w, y):
    clipped = np.clip(pred, 1e-12, 1 - 1e-12)
    logloss = -y * np.log(clipped) - (1 - y) * np.log1p(-clipped)
    brier = y * (1 - pred) ** 2 + (1 - y) * pred**2
    acc = np.where(pred > 0.5, y, np.where(pred < 0.5, 1 - y, 0.5))
    return {
        name: (w * loss).sum(axis=1)
        for name, loss in [("nats", logloss), ("brier", brier), ("accuracy", acc)]
    }


def interval(diff, scenes):
    ids = np.unique(scenes)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ids), (10000, len(ids)))
    counts = np.array([(scenes == s).sum() for s in ids])
    totals = np.array([diff[scenes == s].sum() for s in ids])
    return np.quantile(
        totals[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
    ).tolist()


def best_pairs(pairs, sr, auto):
    codes = {}
    for ix in np.flatnonzero(sr):
        ref, a, b, _ = pairs[ix]
        points = codes.setdefault(ref, Counter())
        points[a] += auto[ix, 0]
        points[b] += 1 - auto[ix, 0]
    top = {ref: {i for i, _ in score.most_common(2)} for ref, score in codes.items()}
    return np.array([s and {a, b} == top[r] for (r, a, b, _), s in zip(pairs, sr)])


def summary(ix, scenes, base, plus, tap):
    report = {"pairs": int(ix.sum()), "scenes": len(np.unique(scenes[ix]))}
    if ix.sum() == 0:
        return report
    report["tap_accuracy"] = tap["accuracy"][ix].mean()
    for m in base:
        diff = (plus[m] - base[m])[ix]
        report[m] = {
            "auto": base[m][ix].mean(),
            "auto_plus_vote": plus[m][ix].mean(),
            "delta": diff.mean(),
            "ci95": interval(diff, scenes[ix]),
        }
    return report


def main(fields, out):
    pairs = get_pairs()
    X, columns = get_data(fields, pairs)
    sr = np.array(["superRes" in a and "superRes" in b for _, a, b, _ in pairs])
    scenes = np.array([r for r, *rem in pairs])
    order = np.random.default_rng(SEED).permutation(np.unique(scenes))
    assignment = {s: i % 5 for i, s in enumerate(order)}
    fold = np.array([assignment[r] for r in scenes])
    k, n, exact = get_counts(pairs)
    w, y = vote_distribution(k, n)
    models = {
        label: predict(X[:, [j, j + len(columns)]], fold, w, y, False)
        for j, label in enumerate(columns)
    }
    auto = predict(X, fold, w, y, False)
    plus = predict(X, fold, w, y, True)
    individual = {}
    for name, q in models.items():
        scores = metric(q, w, y)
        individual[name] = {
            m: {"sr": a[sr].mean(), "all": a.mean()} for m, a in scores.items()
        }
    near = np.abs(auto[:, 0] - 0.5) <= 0.1
    masks = {
        "sr": sr,
        "sr_different_algorithms": sr
        & np.array([method(a) != method(b) for _, a, b, _ in pairs]),
        "sr_close": sr & near,
        "sr_top": best_pairs(pairs, sr, auto),
        "all": np.ones(len(sr), dtype=bool),
        "all_close": near,
        "sr_exact": sr & exact,
    }
    reports = {}
    tap = np.broadcast_to(np.array([0, 1]), y.shape)
    for label, counts in [
        ("nominal", (k, n)),
        ("smallest_denominator", get_counts(pairs, minimum=True)[:2]),
    ]:
        w2, y2 = vote_distribution(*counts)
        m = [metric(q, w2, y2) for q in (auto, plus, tap)]
        reports[label] = {group: summary(ix, scenes, *m) for group, ix in masks.items()}
    # Generalize a calibration learned entirely from non-SR restoration pairs.
    eligible = np.array(["superRes" not in a + b for _, a, b, _ in pairs])
    m = [
        metric(predict(X[:, : 2 * len(columns)], fold, w, y, add_vote, eligible), w, y)
        for add_vote in [False, True]
    ]
    reports["no_sr_calibration"] = summary(sr, scenes, *m, metric(tap, w, y))
    reports["sr_hindsight_majority"] = np.mean(np.max(w[sr], axis=1))
    reports["sr_hindsight_after_first"] = np.mean(
        (w * np.maximum(y, 1 - y)).sum(axis=1)[sr]
    )
    if "pieapp" in columns:
        j = columns.index("pieapp")
        pie = X[:, [j, j + len(columns)]]
        q = models["pieapp"]
        p = predict(pie, fold, w, y, True)
        reports["pieapp_sr"] = summary(
            sr, scenes, *[metric(v, w, y) for v in (q, p, tap)]
        )
        pred = np.broadcast_to(expit(pie[:, 0, None]), w.shape)
        reports["pieapp_sr_raw_accuracy"] = metric(pred, w, y)["accuracy"][sr].mean()
    d = dict(
        seed=SEED,
        features=columns,
        denominator_sr=Counter(map(int, n[sr])),
        individual=individual,
        **reports,
    )
    Path(out + ".json").write_text(json.dumps(d, indent=2) + "\n")
    with open(out + ".csv", "w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "ref",
                "a",
                "b",
                "fraction",
                "fold",
                "k",
                "n",
                "identifiable",
                "auto",
                "plus_if_b",
                "plus_if_a",
            ]
        )
        for i, pair in enumerate(pairs):
            writer.writerow(
                [*pair, fold[i], k[i], n[i], exact[i], auto[i, 0], *plus[i]]
            )
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fields", nargs="+", default=["base", "full", "pie"])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    report = main(args.fields, args.out)
    print(json.dumps(report["nominal"], indent=2))
