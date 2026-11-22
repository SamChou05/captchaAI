"""Spatial labels conditional on independent total counts, evaluated across prompts."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

DRAWS = 48


def onehot(x, cap):
    return np.eye(cap + 1)[np.clip(x, 0, cap).astype(int)]


def hot(values):
    return np.eye(len(np.unique(values)))[np.unique(values, return_inverse=True)[1]]


def folds(groups, rng):
    keys, codes = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(keys))
    return (order % 5)[codes]


def resamples(groups):
    rng = np.random.default_rng(15037)
    keys, codes = np.unique(groups, return_inverse=True)
    g = len(keys)
    w = rng.multinomial(g, np.ones(g) / g, 5000)[:, codes]
    return w / w.sum(1, keepdims=True)


def ridge(x, y, query, weight=5):
    x = np.asarray(x, dtype=float)
    penalty = weight * np.eye(x.shape[1])
    penalty[0, 0] = 0
    return query @ solve(x.T @ x + penalty, x.T @ y, assume_a="pos")


def normalize(x):
    p = np.clip(x, 0, 1)
    return p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)


def capped(prob, k):
    result = np.zeros((len(k), 4))
    for i in range(prob.shape[1]):
        result[np.arange(len(k)), np.minimum(i, k)] += prob[:, i]
    return result


def gate(d):
    k = d["total"]
    present = k > 0
    n = len(k)
    human = d["answers"][:, 0, 3:]
    relation = d["answers"][:, 2, 3:]
    m = d["codex_staged"]
    q = d["qwen_total"]
    votes = {
        "Human": (human > 0).mean(axis=1),
        "Codex staged": (m[:, 0] > 0).astype(float),
        "Qwen total": (q.argmax(axis=1) > 0).astype(float),
        "Qwen three options": (d["qwen_threeway"].argmax(axis=1) != 0).astype(float),
        "Grounding DINO": (d["gd_count"] > 0).astype(float),
        "Always present": np.ones(n),
    }
    exact = {
        "Human": ((human == k[:, None]) & (relation <= k[:, None])).mean(1),
        "Codex staged": ((m[:, 0] == k) & (m[:, 2] <= k)),
        "Qwen staged": ((q.argmax(1) == k) & (d["qwen_staged"].argmax(1) <= k)),
    }
    lexical = np.column_stack(
        [np.ones(n), hot(d["noun"]), hot(d["anchor"]), hot(d["side"])]
    )
    visual = np.column_stack(
        [
            np.ones(n),
            q[:, 0],
            np.log(q[:, 0] + 1e-7) / 5,
            d["qwen_threeway"][:, 0],
            m[:, 0] == 0,
            m[:, 1] == 1,
            d["gd_scores"],
        ]
    )
    if "molmo_total" in d:
        p = (d["molmo_total"] > 0).astype(float)
        visual = np.column_stack((visual, p))
        votes["Molmo total"] = p
    rng = np.random.default_rng(3291)
    for name, x in [
        ("Question only", lexical),
        ("Calibrated visual", visual),
        ("Calibrated joint", np.column_stack([visual, lexical[:, 1:]])),
    ]:
        val = np.zeros(n)
        for _ in range(DRAWS):
            fold = folds(d["dataset_id"], rng)
            for i in range(5):
                test = fold == i
                p = ridge(x[~test], present[~test], x[test])
                val[test] += (p >= 0.5) / DRAWS
        votes[name] = val
    # Balance both answers within identical relational questions to remove
    # the possibility of exploiting different nouns in the two conditions.
    question = d["questions"][:, 2]
    matching = np.zeros(n)
    for text in np.unique(question):
        ids = question == text
        if np.any(ids & present) and np.any(ids & ~present):
            for val in (0, 1):
                mask = ids & (present == val)
                matching[mask] = 1 / mask.sum()
    result = {}
    regions = {
        "all": np.ones(n, bool),
        "absent": ~present,
        "present": present,
        "single": k == 1,
        "single or absent": k <= 1,
        "matched": matching > 0,
    }
    for key, mask in regions.items():
        weights = matching[mask] if key == "matched" else np.ones(mask.sum())
        score = {name: np.where(present, p, 1 - p)[mask] for name, p in votes.items()}
        b = resamples(d["dataset_id"][mask]) * weights
        b /= b.sum(1, keepdims=True)
        diff = score["Human"] - score["Calibrated joint"]
        result[key] = {
            "n": int(mask.sum()),
            "prompts": len(np.unique(d["dataset_id"][mask])),
            "presence_check": {
                k: float(np.average(v, weights=weights)) for k, v in score.items()
            },
            "human_minus_calibrated_joint_ci": np.percentile(
                b @ diff, [2.5, 97.5]
            ).tolist(),
            "total_and_bound_check": {
                k: float(np.average(v[mask], weights=weights)) for k, v in exact.items()
            },
        }
    return result


def forecasts(d):
    k = d["total"]
    raw = {"Codex known": d["codex_known"]}
    for name, index in [
        ("Codex direct", d["codex_direct"]),
        ("Codex staged", d["codex_staged"][:, 2]),
        ("Detector geometry", d["gd_geom"]),
    ]:
        raw[name] = onehot(np.minimum(index, k), 3)
    raw["Soft geometry"] = d["gd_geom_soft"]
    for label in ("direct", "staged", "known"):
        raw["Qwen " + label] = capped(d["qwen_" + label], k)
    if "molmo_geom" in d:
        for name, field in [
            ("Molmo geometry", "molmo_geom"),
            ("Molmo scaled", "molmo_scaled"),
            ("Molmo direct", "molmo_direct"),
            ("Molmo points", "molmo_relation_points"),
        ]:
            raw[name] = onehot(np.minimum(d[field], k), 3)
        raw["Molmo soft geometry"] = d["molmo_soft"]
    return raw


def scoring(y, p):
    correct = (y.argmax(axis=-1) == p.argmax(axis=-1)).astype(float)
    loss = np.square(p - y).sum(axis=-1)
    if y.shape[-1] == 2:
        loss *= 0.5
    return np.stack([correct, loss], axis=-1)


def spatial(data, outcome):
    d = {k: v[data["total"] > 0] for k, v in data.items()}
    k = d["total"]
    n = len(k)
    group = d["dataset_id"]
    rs = d["answers"][:, 2, 3:]
    totals = d["answers"][:, 0, 3:]
    assert np.all(rs == np.rint(rs)) and np.all(rs <= k[:, None])
    # Only the independently reported total's presence is used to accept the visitor.
    accepted = totals > 0
    vals = forecasts(d)
    if outcome == "Exact":
        y = onehot(rs, 3)
    else:
        by_any = outcome == "Any"
        y = onehot((rs > 0) if by_any else (rs == k[:, None]), 1)
        for key, p in vals.items():
            prob = 1 - p[:, 0] if by_any else p[np.arange(n), k]
            vals[key] = np.column_stack([1 - prob, prob])
        if by_any:
            three = d["qwen_threeway"]
            vals["Qwen three options"] = three[:, 1:] / three[:, 1:].sum(
                axis=1, keepdims=True
            )
    # The known total and side are available to the lab for every method.
    key = np.column_stack([np.ones(n), hot(k), hot(d["side"])])
    x = np.column_stack([key, *vals.values(), d["gd_min_dist"], d["gd_scores"]])
    group_names = ["Codex known", "Codex staged", "Qwen known", "Soft geometry"]
    if "Molmo geometry" in vals:
        group_names.extend(["Molmo soft geometry", "Molmo direct"])
    if "Qwen three options" in vals:
        group_names.append("Qwen three options")
    machine = np.mean([vals[k] for k in group_names], axis=0)
    vals["Fixed ensemble"] = machine
    classes = machine.shape[-1]
    # For each image, use workers 4 and 5 in both directions as reviewer and scorer.
    pairs = y[:, ::-1, :]
    tiled = np.repeat(x[:, None, :], 2, axis=1)
    fresh = y * accepted[:, :, None]
    extra = np.concatenate([tiled, fresh], axis=-1)
    mean_score = {}
    for name, p in vals.items():
        mean_score[name] = scoring(pairs, p[:, None, :]).mean(axis=1)
    mean_score["Human only"] = scoring(pairs, y).mean(axis=1)
    rng = np.random.default_rng(498105)
    for _ in range(DRAWS):
        fold = folds(group, rng)
        for i in range(5):
            te = fold == i
            tr = ~te
            avg = y[tr].mean(axis=1)
            hist = normalize(ridge(x[tr], avg, x[te]))
            pred = {
                "History": hist[:, None, :],
                "Key only": normalize(ridge(key[tr], avg, key[te]))[:, None, :],
            }
            # Learn how much to trust a new worker from other prompts' pairs.
            sup = extra[tr].reshape((-1, extra.shape[-1]))
            label = pairs[tr].reshape((-1, classes))
            with_h = normalize(ridge(sup, label, extra[te], weight=10))
            pred["History plus one accepted answer"] = np.where(
                accepted[te, :, None], with_h, hist[:, None, :]
            )
            # Training product. One response on each of 64 other generated images.
            # No response on the item being scored.
            ix = np.flatnonzero(tr)
            who = rng.integers(0, 2, len(ix))
            mask = accepted[ix, who]
            sub = rng.choice(np.flatnonzero(mask), 64, replace=False)
            samples = ix[sub]
            human = y[samples, who[sub]]
            for name, labels in [
                ("Fit 64 human", human),
                ("Fit 64 automatic", machine[samples]),
            ]:
                p = normalize(ridge(x[samples], labels, x[te]))
                pred[name] = p[:, None, :]
            for name, p in pred.items():
                dst = mean_score.setdefault(name, np.zeros((n, 2)))
                dst[te] += scoring(pairs[te], p).mean(axis=1) / DRAWS
    regions = {
        "all": np.ones(n, bool),
        "single": k == 1,
        "multiple": k >= 2,
        "horizontal": np.isin(d["side"], ["left", "right"]),
        "vertical": np.isin(d["side"], ["above", "below"]),
    }
    report = {}
    for region, mask in regions.items():
        b = resamples(group[mask])
        delta = {}
        added = "History plus one accepted answer"
        for new, old in [
            (added, "Codex known"),
            ("Human only", "Codex known"),
            (added, "History"),
            (added, "Fixed ensemble"),
            (added, "Codex staged"),
            ("Fit 64 human", "Fit 64 automatic"),
            ("Fit 64 human", "Fixed ensemble"),
            ("Human only", "Codex staged"),
        ]:
            diff = (mean_score[new] - mean_score[old])[mask]
            delta[new + " vs " + old] = np.percentile(
                b @ diff, [2.5, 97.5], axis=0
            ).T.tolist()
        report[region] = {
            "n": int(mask.sum()),
            "groups": len(np.unique(group[mask])),
            "answer_share": y[mask].mean(axis=(0, 1)).tolist(),
            "means": {k: v[mask].mean(axis=0).tolist() for k, v in mean_score.items()},
            "delta95": delta,
        }
    return report


def run(data):
    return {
        "gate": gate(data),
        "metrics": ["agreement", "brier"],
        **{k: spatial(data, k) for k in ("Any", "All", "Exact")},
    }


if __name__ == "__main__":
    with np.load(Path(__file__).with_name("cases.npz")) as archive:
        data = dict(archive)
    print(json.dumps(run(data), indent=2))
