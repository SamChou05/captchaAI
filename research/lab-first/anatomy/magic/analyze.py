"""Evaluate a 128-label QA ranker transferring across generator families."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

TAG = "L3: Hand Structure Deformity"
DRAWS = 100
SEED = 8731


def column(rows, path, field):
    records = [json.loads(line) for line in Path(path).read_text().splitlines()]
    by_name = {r["file"]: r[field] for r in records}
    assert len(records) == len(by_name) == len(rows)
    return np.array([by_name[r["file"]] for r in rows], dtype=float)


def load_data():
    rows = json.loads(Path("cohort.json").read_text())
    labels = {
        r["images"]: r["response"]
        for r in map(json.loads, Path(".work/test.jsonl").open())
    }
    y = np.array([TAG in json.dumps(labels[r["name"]]) for r in rows], dtype=float)
    normal = np.array([labels[r["name"]]["Whether Normal"] for r in rows])
    assert normal.dtype == bool and not np.any(normal & (y == 1))
    families = np.array([r["family"] for r in rows])
    s = column(rows, "specialist.jsonl", "hand")
    assert np.isin(s, [0, 1]).all()
    with np.load("general.npz") as q:
        assert list(q["files"]) == [r["file"] for r in rows]
        sizes = q["sizes"]
        full, zoom = q["full_score"], q["zoom_score"]
        hidden = (q["full"].astype(float) + q["zoom"].astype(float)) / 2
    mean = expit((full + zoom) / 2)
    fusion = (s + mean) / 2
    direct = dict(
        random=np.full(len(y), 0.5),
        native=s,
        full=expit(full),
        zoom=expit(zoom),
        mean_qwen=mean,
        fusion=fusion,
    )
    b = expit(column(rows, "binary.jsonl", "logit"))
    direct.update(binary=b, native_binary=(s + b) / 2)
    reader = list(csv.reader(open("reader.csv")))
    assert [r[0] for r in reader] == [r["id"] for r in rows]
    score = np.array([int(r[1]) / 100 for r in reader])
    assert np.all((score >= 0) & (score <= 1))
    direct.update(reader=score, native_reader=(s + score) / 2)
    direct["old_prompt"] = column(rows, "prior.jsonl", "score")
    few = column(rows, "people.jsonl", "count") < 3
    direct.update(few_people=few.astype(float), policy=few * fusion)
    rank = np.zeros(len(y))
    ensemble = [direct[k] for k in ("native", "mean_qwen", "reader", "binary")]
    for family in np.unique(families):
        m = families == family
        rank[m] = np.mean([rankdata(v[m]) - 0.5 for v in ensemble], axis=0) / m.sum()
    direct["rank_ensemble"] = rank
    geom = []
    for row, (width, height) in zip(rows, sizes, strict=True):
        x1, y1, x2, y2, confidence = np.array(row["boxes"]).T
        geom.append(
            [
                np.log(((x2 - x1) * (y2 - y1)).max() / (width * height)),
                confidence.max(),
                len(x1),
            ]
        )
    explicit = np.column_stack([full, zoom, s, geom])
    unseen = np.array([not r["exposed"] for r in rows])
    subsets = dict(
        all=np.ones(len(y), bool), hand_or_normal=normal | (y == 1), unseen=unseen
    )
    broad = np.array(
        ["L3: Abnormal Human Anatomy" in json.dumps(labels[r["name"]]) for r in rows]
    ) & (y == 0)
    subsets.update(no_broad=~broad, few_people=few)
    classes = {
        "hand": y,
        "normal": normal,
        "broad": broad,
        "other": ~(normal | broad | (y == 1)),
    }
    return y, families, subsets, direct, explicit, hidden, classes


def ridge(kernel, train, test, targets):
    cross = kernel[np.ix_(test, train)]
    k = kernel[np.ix_(train, train)] + np.eye(len(train))
    bias = targets.mean(axis=0)
    return cross @ np.linalg.solve(k, targets - bias) + bias


def explicit_kernel(x, train):
    z = (x - x[train].mean(axis=0)) / np.maximum(x[train].std(axis=0), 1e-8)
    return z @ z.T / z.shape[1]


def fit(y, families, direct, explicit, hidden):
    preds = {k: v[None, :] for k, v in direct.items()}
    pseudo = {"pseudo": direct["fusion"]}
    for key in ("binary", "reader", "policy", "old_prompt"):
        pseudo["pseudo_" + key] = direct[key]
    models = ["human", "shuffled", *pseudo]
    expanded = np.column_stack([explicit, *[direct[k] for k in ("binary", "reader")]])
    with_policy = np.column_stack([explicit, direct["few_people"], direct["policy"]])
    with_prior = np.column_stack([expanded, direct["old_prompt"]])
    for key in [
        *models,
        "explicit",
        "human_expanded",
        "pseudo_expanded",
        "human_plus_prior",
        "human_with_policy",
        "pseudo_with_policy",
    ]:
        preds[key] = np.full((DRAWS, len(y)), np.nan)
    rng = np.random.default_rng(SEED)
    for family in np.unique(families):
        donors = np.flatnonzero(families != family)
        test = np.flatnonzero(families == family)
        for draw in range(DRAWS):
            train = rng.choice(donors, 128, replace=False)
            shuffled = y[train].copy()
            for other in np.unique(families[train]):
                mask = families[train] == other
                shuffled[mask] = rng.permutation(shuffled[mask])
            targets = np.column_stack(
                [y[train], shuffled, *[v[train] for v in pseudo.values()]]
            )
            # Transform coordinates relative to the donor subset only.
            k = explicit_kernel(explicit, train)
            means = hidden[:, train].mean(axis=1)
            g = hidden - means[:, None] - means[None, :] + means[train].mean()
            g /= np.diag(g)[train].mean()
            est = ridge((g + k) / 2, train, test, targets)
            for name, p in zip(models, est.T, strict=True):
                preds[name][draw, test] = p
            preds["explicit"][draw, test] = ridge(k, train, test, y[train])
            k2 = explicit_kernel(expanded, train)
            ext = np.column_stack([y[train], direct["rank_ensemble"][train]])
            result = ridge((g + k2) / 2, train, test, ext)
            preds["human_expanded"][draw, test] = result[:, 0]
            preds["pseudo_expanded"][draw, test] = result[:, 1]
            k_policy = explicit_kernel(with_policy, train)
            paired = np.column_stack([y[train], direct["policy"][train]])
            scores = ridge((g + k_policy) / 2, train, test, paired)
            preds["human_with_policy"][draw, test] = scores[:, 0]
            preds["pseudo_with_policy"][draw, test] = scores[:, 1]
            k3 = explicit_kernel(with_prior, train)
            preds["human_plus_prior"][draw, test] = ridge(
                (g + k3) / 2, train, test, y[train]
            )
    assert all(np.isfinite(p).all() for p in preds.values())
    return preds


def budget(n):
    return (n + 3) // 4


def hits(y, scores):
    k = budget(scores.shape[-1])
    cut = np.partition(scores, -k, axis=-1)[..., -k, None]
    above = scores > cut
    tied = scores == cut
    weight = (k - above.sum(axis=-1)) / tied.sum(axis=-1)
    return (y * above).sum(axis=-1) + weight * (y * tied).sum(axis=-1)


def ap(y, scores):
    if y.sum() == 0:
        return 0.0
    ix = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[ix])), len(ix) - 1]
    true = np.cumsum(y[ix])[ends]
    return (true / (ends + 1)) @ np.diff(true, prepend=0) / y.sum()


def metrics(y, families, p):
    found = np.zeros(len(p))
    weighted = 0
    for f in np.unique(families):
        mask = families == f
        found += hits(y[mask], p[:, mask])
        weighted += mask.mean() * np.mean([ap(y[mask], s[mask]) for s in p])
    calls = p >= 0.5
    f1 = 2 * (calls * y).sum(axis=1) / np.maximum(calls.sum(axis=1) + y.sum(), 1)
    brier = ((np.clip(p, 0, 1) - y) ** 2).mean()
    return dict(
        found=found.mean(),
        first_draw=found[0],
        sd_draws=found.std(),
        ap=weighted,
        f1=f1.mean(),
        brier=brier,
    )


def resample(y, families, preds):
    # Rerank every fitted probe on the same resampled images, then average the yields.
    rng = np.random.default_rng(SEED + 1)
    boot = {name: np.zeros(2000) for name in preds}
    for f in np.unique(families):
        group = np.flatnonzero(families == f)
        for start in range(0, 2000, 25):
            idx = rng.choice(group, (25, len(group)))
            for name, p in preds.items():
                boot[name][start : start + 25] += hits(y[idx], p[:, idx]).mean(axis=0)
    return {
        base: {
            name: np.quantile(boot[base] - out, [0.025, 0.975]).tolist()
            for name, out in boot.items()
            if name != base
        }
        for base in ("human", "human_expanded", "human_plus_prior", "human_with_policy")
    }


def main():
    y, families, subsets, direct, explicit, hidden, classes = load_data()
    preds = fit(y, families, direct, explicit, hidden)
    report = {}
    for f in np.unique(families):
        subsets[f] = families == f
    for part, m in subsets.items():
        review = sum(budget(np.sum(m & (families == f))) for f in np.unique(families))
        report[part] = dict(
            n=int(m.sum()),
            positive=int(y[m].sum()),
            unexposed=int((subsets["unseen"] & m).sum()),
            budget=int(review),
            metrics={
                name: metrics(y[m], families[m], p[:, m]) for name, p in preds.items()
            },
        )
    groups = [families == f for f in np.unique(families)]
    report["selection_mix"] = {}
    for name, p in preds.items():
        report["selection_mix"][name] = {
            k: sum(hits(v[m], p[:, m]).mean() for m in groups)
            for k, v in classes.items()
        }
    report["paired_difference_ci"] = resample(y, families, preds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
