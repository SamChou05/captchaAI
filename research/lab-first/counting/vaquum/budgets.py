"""Matched small human and automatic label budgets for previously unseen nouns."""

import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import isotonic_regression

from models import (
    QUANT,
    count_judgments,
    error,
    folds,
    image_features,
    learn,
    predict,
    save,
    summarize,
)

BUDGETS = [1, 8, 32, 128]
DRAWS = 50


def isotonic(count, y, test, increasing):
    xs, j = np.unique(count, return_inverse=True)
    weight = np.bincount(j)
    curve = isotonic_regression(
        np.bincount(j, weights=y) / weight, weights=weight, increasing=increasing
    ).x
    return np.interp(test, xs, curve)


def forecast(data, q):
    ds, votes, auto, features = data
    image, who, y = votes[q]
    V = auto[q][image]
    category = ds["object"][image]
    count = ds["count"][image]
    full = features["rich"][image]
    simple = features["count"][image]
    z = defaultdict(lambda: np.zeros((len(y), 2)))
    count_qwen = count_judgments(count)[q]
    targets = np.column_stack([y, V, count_qwen])
    z["raw_count_qwen"] = error(count_qwen, y)
    z["raw_vlm"] = error(V, y)
    z["neutral"] = error(np.full_like(V, 50), y)
    draw_wins = defaultdict(list)
    seq = np.random.default_rng(85278)
    for tr, te in folds(category, who):
        for k, x in features.items():
            x = x[image]
            z["all_" + k][te] = error(predict(x[te], learn(x[tr], y[tr])), y[te])
        z["all_isotonic"][te] = error(
            isotonic(count[tr], y[tr], count[te], q == "many"), y[te]
        )
        z["all_auto_count"][te] = error(
            predict(simple[te], learn(simple[tr], V[tr])), y[te]
        )
        older = np.flatnonzero(tr)
        for draw in range(DRAWS):
            ix = seq.permutation(older)
            _, u = np.unique(image[ix], return_index=True)
            ids = seq.choice(ix[u], 256, replace=False)
            first = ids[:128]
            for n in BUDGETS:
                # Warm arms all start from exactly the same 128 human labels.
                added = ids[128 : 128 + n]
                both = np.r_[first, added]
                yp = targets[first[:n]]
                h, v, cq = predict(full[te], learn(full[first[:n]], yp)).T
                c = predict(simple[te], learn(simple[first[:n]], y[first[:n]]))
                mixed = np.column_stack([y[both], np.r_[y[first], V[added]]])
                hh, hv = predict(full[te], learn(full[both], mixed)).T
                from_teacher = np.r_[first[:32], added]
                updates = np.column_stack(
                    [np.r_[count_qwen[first[:32]], y[added]], count_qwen[from_teacher]]
                )
                th, tt = predict(full[te], learn(full[from_teacher], updates)).T
                draw_wins[str(n)].append(
                    np.mean((th - y[te]) ** 2) < np.mean((tt - y[te]) ** 2)
                )
                for tag, val in [
                    ("teacher_plus_human", th),
                    ("teacher_plus_auto", tt),
                    ("human", h),
                    ("vlm", v),
                    ("count_qwen", cq),
                    ("count", c),
                    ("add_human", hh),
                    ("add_vlm", hv),
                ]:
                    z[f"{tag}_{n}"][te] += error(val, y[te]) / DRAWS
    return category, who, count, z, draw_wins


def scores(parts):
    agg = {
        "random_draws": {
            n: {
                "improved": int(sum(sum(part[4][n]) for part in parts)),
                "total": sum(len(part[4][n]) for part in parts),
            }
            for n in parts[0][4]
        }
    }
    cats = np.concatenate([p[0] for p in parts])
    people = np.concatenate([p[1] for p in parts])
    count = np.concatenate([p[2] for p in parts])
    vals = {k: np.concatenate([p[3][k] for p in parts]) for k in parts[0][3]}
    pairs = [
        ("all_rich", "all_count"),
        ("all_cv", "all_count"),
        ("all_rich", "all_cv"),
        ("all_rich", "all_isotonic"),
    ]
    for n in BUDGETS:
        pairs.extend(
            [
                (f"human_{n}", f"vlm_{n}"),
                (f"human_{n}", f"count_{n}"),
                (f"add_human_{n}", "human_128"),
                (f"add_human_{n}", f"add_vlm_{n}"),
                (f"human_{n}", "all_count"),
                (f"human_{n}", "all_auto_count"),
                (f"human_{n}", "raw_vlm"),
                (f"human_{n}", "raw_count_qwen"),
                (f"human_{n}", f"count_qwen_{n}"),
                (f"teacher_plus_human_{n}", "count_qwen_32"),
                (f"teacher_plus_human_{n}", f"teacher_plus_auto_{n}"),
                (f"teacher_plus_human_{n}", "raw_count_qwen"),
            ]
        )
    for name, mask in [("all", np.ones(len(count), bool)), ("small", count <= 15)]:
        agg[name] = summarize(
            cats[mask], people[mask], {k: v[mask] for k, v in vals.items()}, pairs
        )
    return agg


def run():
    data = image_features()
    results = {q: forecast(data, q) for q in QUANT}
    out = {k: scores([v]) for k, v in results.items()}
    out["pooled"] = scores([results["a few"], results["many"]])
    return out


if __name__ == "__main__":
    r = run()
    save("budgets.json", r, "--check" in sys.argv)
    print({k: round(v["rmse"], 2) for k, v in r["pooled"]["all"]["means"].items()})
