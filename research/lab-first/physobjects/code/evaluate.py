"""Compare fixed model predictions and 64-label training in PhysObjects and measured objects."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

CONCEPTS = ["mass", "fragility", "deformability"]
EXCHANGE = np.array([1, 0, 2, 3])


def components(rows):
    def field(k):
        return np.array([r[k] for r in rows])

    n = len(rows)
    bins = field("bins")
    delta = bins[:, 0] - bins[:, 1]
    which = np.where(delta > 0, 0, np.where(delta < 0, 1, 2))
    equal = np.zeros((n, 4))
    equal[:, 2] = 1
    pred = {
        "always_equal": equal,
        "category": np.eye(4)[which],
        "image": field("image"),
        "name": field("name"),
        "codex": np.eye(4)[field("codex")],
    }
    # Simple automated ensemble with no target labels.
    pred["ensemble"] = np.mean(
        [pred[s] for s in ("category", "name", "image", "codex")], axis=0
    )
    pred["smoothed_codex"] = 0.6 * pred["codex"] + 0.4 * np.array(
        [0.35, 0.35, 0.25, 0.05]
    )
    matrices = []
    for order in (1, -1):
        columns = [
            pred[k] if order == 1 else pred[k][:, EXCHANGE]
            for k in ("name", "image", "codex")
        ]
        side = order * (1 - 2 * field("side"))
        matrices.append(
            np.column_stack(
                (*columns, side, delta * order / 3, np.abs(delta) / 3, field("same"))
            )
        )
    return field, pred, matrices


def train(train_rows, test_rows):
    fld, base, x = components(train_rows)
    _qfld, models, z = components(test_rows)
    results = {k: v[None] for k, v in models.items()}
    probs = fld("labels")
    rng = np.random.default_rng(716)
    draws = rng.integers(0, 3, (100, len(train_rows)))
    collected = probs[np.arange(len(probs)), draws]
    labels = {
        k: [np.eye(4)[v.argmax(1)]]
        for k, v in base.items()
        if k in ("image", "name", "codex", "category")
    }
    labels["ensemble"] = [base["ensemble"]]
    labels["smoothed_codex"] = [base["smoothed_codex"]]
    labels["human1"] = [np.eye(4)[a] for a in collected]
    labels["human3"] = [np.eye(4)[probs].mean(axis=1)]
    for name, tgts in labels.items():
        results["trained_" + name] = np.stack([fit_model(x, z, t) for t in tgts])
    return results


def fit_model(x, z, target, effective_weight=1):
    features = np.repeat(np.concatenate(x), 4, axis=0)
    outcomes = np.tile(np.arange(4), len(x[0]) * 2)
    weights = (
        np.concatenate((target, target[:, EXCHANGE])).ravel() * effective_weight / 2
    )
    model = LogisticRegression(C=1, max_iter=400)
    keep = weights > 0
    if len(set(outcomes[keep])) == 1:
        return np.tile(np.eye(4)[outcomes[keep][0]], (len(z[0]), 1))
    model.fit(features[keep], outcomes[keep], sample_weight=weights[keep])
    p = np.zeros((len(z[0]) * 2, 4))
    p[:, model.classes_] = model.predict_proba(np.concatenate(z))
    a, b = np.split(p, 2)
    return (a + b[:, EXCHANGE]) / 2


def extended(rows, cheap=False):
    fld, _, both = components(rows)
    margin = fld("single")[:, 0] - fld("single")[:, 1]
    if cheap:
        both = [np.column_stack([v[:, :8], v[:, 13:]]) for v in both]
    x = [
        np.column_stack([v, margin * s, np.abs(margin)]) for v, s in zip(both, [1, -1])
    ]
    return x


def supplemental(train, test, old):
    field, orig, _ = components(train)
    margin = np.array([r["single"][0] - r["single"][1] for r in test])
    pick = np.where(margin > 0.5, 0, np.where(margin < -0.5, 1, 2))
    results = {"single": np.eye(4)[pick][None]}
    seed = np.random.default_rng(716)
    votes = field("labels")
    raw = votes[np.arange(len(votes)), seed.integers(0, 3, (100, len(votes)))]
    labels = {
        "human1": np.eye(4)[raw],
        "human3": [np.eye(4)[votes].mean(1)],
        "codex": [orig["codex"]],
        "ensemble": [orig["ensemble"]],
    }
    for name, cheap in [("extended", False), ("cheap", True)]:
        x = extended(train, cheap)
        z = extended(test, cheap)
        for kind, tgt in labels.items():
            results[name + "_" + kind] = np.stack([fit_model(x, z, v) for v in tgt])
    other = extended(old)
    target = np.eye(4)[[r["labels"] for r in old]].mean(1)
    results["historical"] = fit_model(other, extended(test), target)[None]
    return results


def with_one(rows):
    ballot = np.eye(4)[[r["labels"] for r in rows]]
    others = (ballot.sum(1, keepdims=True) - ballot) / 2
    x = extended(rows)
    targets = others.reshape(-1, 4)
    flat = ballot.reshape(-1, 4)
    designs = [
        np.column_stack([np.repeat(v, 3, axis=0), w])
        for v, w in zip(x, [flat, flat[:, EXCHANGE]])
    ]
    return designs, targets


def conditioned(train, test):
    x, tgt = with_one(train)
    z, actual = with_one(test)
    p = fit_model(x, z, tgt, 1 / 3)
    best = p == p.max(1, keepdims=True)
    score = (best * actual).sum(1) / best.sum(1)
    brier = 1 + (p * p).sum(-1) - 2 * (p * actual).sum(-1)
    return (
        np.stack([score, brier, np.full(len(p), np.nan)], axis=1)
        .reshape(len(test), 3, 3)
        .mean(1)
    )


def losses(rows, models, measured=False):
    fld, _, _ = components(rows)
    n = len(rows)
    if measured:
        label = fld("answer")
        truth = np.eye(4)[label]
        models["image2mass"] = np.eye(4)[fld("original")][None]
        eligible = np.ones(n, bool)
    else:
        votes = fld("labels")
        truth = np.eye(4)[votes].mean(axis=1)
        label = truth.argmax(1)
        eligible = (label < 2) & (truth.max(1) > 0.5)
    data = {}
    for name, p in models.items():
        best = p == p.max(axis=-1, keepdims=True)
        hit = np.sum(truth * best, axis=-1) / best.sum(axis=-1)
        brier = 1 + (p * p).sum(-1) - 2 * (truth * p).sum(-1)
        sign = np.sign(p[:, :, 0] - p[:, :, 1])
        if name in ("codex", "smoothed_codex"):
            sign = (1 - 2 * fld("side"))[None, :]
        if name == "single":
            sign = np.sign(fld("single")[:, 0] - fld("single")[:, 1])[None, :]
        forced = np.where(
            eligible[None, :], (1 + sign * (1 - 2 * label)[None, :]) / 2, np.nan
        )
        data[name] = np.stack((hit, brier, forced), axis=-1).mean(axis=0)
    if not measured:
        rate = (3 * truth * (3 * truth - 1)).sum(-1) / 6
        data["person"] = np.column_stack([rate, 2 * (1 - rate), np.full(n, np.nan)])
    return data


def inputs():
    d = json.loads(Path("records.json").read_text())
    rows = []
    measure = d["measured"]
    catalog = {}
    for concept in CONCEPTS:
        train_rows = [
            r for r in d["phys"] if r["concept"] == concept and r["split"] == "train"
        ]
        test_rows = [
            r for r in d["phys"] if r["concept"] == concept and r["split"] == "test"
        ]
        assert len(train_rows) == 64
        for k in ("objects", "names", "ids"):
            held = {a for r in test_rows for a in r[k]}
            assert held.isdisjoint(a for r in train_rows for a in r[k])
        pred = train(train_rows, test_rows)
        block = {name for r in test_rows for name in r["names"]}
        old = [
            r
            for r in d["phys"]
            if r["split"] == "train"
            and r["concept"] != concept
            and block.isdisjoint(r["names"])
        ]
        pred.update(supplemental(train_rows, test_rows, old))
        loss = losses(test_rows, pred)
        loss["one_here"] = conditioned(train_rows, test_rows)
        rows.extend(test_rows)
        for k, v in loss.items():
            catalog.setdefault(k, []).append(v)
        if concept == "mass":
            trained = train(train_rows, measure)
            trained.update(supplemental(train_rows, measure, old))
            measured = losses(measure, trained, True)
            cats = {k for r in train_rows for k in r["names"]}
            for r in measure:
                r["novel"] = cats.isdisjoint(r["names"])
    return (rows, {k: np.concatenate(v) for k, v in catalog.items()}), (
        measure,
        measured,
    )


def summary(rows, data, measured):
    fld, pred, _ = components(rows)
    diff = pred["image"].argmax(axis=1) != fld("codex")
    tests = {
        "all": np.ones(len(rows), bool),
        "models_disagree": diff,
        "category_disagrees": pred["category"].argmax(1) != fld("codex"),
    }
    if measured:
        tests.update(
            close=fld("ratio") < 1.5, far=fld("ratio") >= 1.5, new=fld("novel")
        )
    else:
        tests.update(same=fld("same"), different=~fld("same"))
        tests.update({k: fld("concept") == k for k in CONCEPTS})
    target = ["accuracy", "brier", "binary"]
    comparisons = [
        ("trained_human1", k)
        for k in [
            "codex",
            "ensemble",
            "trained_codex",
            "trained_image",
            "trained_ensemble",
            "smoothed_codex",
            "trained_smoothed_codex",
        ]
    ]
    comparisons.extend([("trained_human3", "codex"), ("image", "name")])
    comparisons.extend(
        [
            ("extended_human1", "historical"),
            ("cheap_human1", "cheap_codex"),
            ("cheap_human1", "cheap_ensemble"),
            ("cheap_human1", "category"),
            ("extended_human1", "extended_codex"),
            ("extended_human1", "extended_ensemble"),
        ]
    )
    if not measured:
        comparisons.extend(
            [
                ("person", "codex"),
                ("one_here", "extended_human3"),
                ("one_here", "trained_ensemble"),
            ]
        )
    result = {}
    for scenario, mask in tests.items():
        idx = np.flatnonzero(mask)
        pairs = fld("objects")[idx]
        _, unique = np.unique(pairs, return_inverse=True)
        groups = unique.reshape(pairs.shape)
        n = len(idx)
        objects = int(groups.max() + 1)
        rng = np.random.default_rng(13729)
        w = rng.multinomial(n, np.full(n, 1 / n), size=5000)
        obj = rng.multinomial(objects, np.full(objects, 1 / objects), size=5000)
        ow = obj[:, groups[:, 0]] * obj[:, groups[:, 1]]
        names = ["binary"] if measured else target
        rating = {}
        for key, v in data.items():
            rating[key] = {}
            for name in names:
                val = v[mask, target.index(name)]
                if np.isfinite(val).any():
                    rating[key][name] = float(np.nanmean(val))
        differences = {}
        for left, right in comparisons:
            delta = data[left][mask] - data[right][mask]
            compare = {}
            for name in names:
                val = delta[:, target.index(name)]
                good = np.isfinite(val)
                if not good.any():
                    continue
                out = {"delta": float(val[good].mean())}
                for mode, weights in [("pairs", w), ("objects", ow)]:
                    sz = weights[:, good].sum(1)
                    boots = weights[sz > 0][:, good] @ val[good] / sz[sz > 0]
                    out[mode + "_ci95"] = np.quantile(boots, [0.025, 0.975]).tolist()
                compare[name] = out
            differences[left + " vs " + right] = compare
        table = {
            "n": n,
            "objects": objects,
            "binary_n": int(np.isfinite(data["codex"][idx, 2]).sum()),
            "scores": rating,
            "differences": differences,
        }
        if not measured:
            g = fld("labels")[mask]
            table["equal_fraction"] = float((g == 2).mean())
            table["unclear_fraction"] = float((g == 3).mean())
        result[scenario] = table
    return result


if __name__ == "__main__":
    a, b = inputs()
    out = {"crowd": summary(*a, False), "measured": summary(*b, True)}
    print(json.dumps(out, indent=2))
