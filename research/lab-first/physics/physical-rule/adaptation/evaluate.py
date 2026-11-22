"""Evaluate 64-prompt acquisition and 160-prompt held-out video selection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata, spearmanr

LAMBDAS = np.array([0.01, 0.1, 1, 10, 100])
DEV = np.arange(64)
TEST = np.arange(64, 224)


def load(size=224):
    m = list(map(json.loads, Path("blind_manifest.jsonl").read_text().splitlines()))
    assert len(m) == 448 and len({r["caption"] for r in m}) == 224
    for i in range(224):
        a, b = m[2 * i : 2 * i + 2]
        assert (a["generator"], b["generator"]) == ("wan", "ray2")
        assert a["role"] == b["role"] == ("adapt" if i < 64 else "eval")
        assert a["caption"] == b["caption"]

    def table(path):
        with Path(path).open() as f:
            return {x["video_url"]: x for x in csv.DictReader(f)}

    source = table("test.data")
    published = table("scores.csv")
    refs = np.array([float(source[r["url"]]["pc"]) for r in m])
    auto = [published[r["url"]] for r in m]
    assert np.array_equal(refs, [float(r["pc"]) for r in auto])
    assert np.all((refs >= 1) & (refs <= 5) & (refs == np.round(refs)))
    assert all(r["generator"] == v["model_name"] for r, v in zip(m, auto))
    model = {
        field: (np.array([float(x[field + "_pred"]) for x in auto]) - 1) / 4
        for field in ["pc", "sa"]
    }
    f = np.load("features.npz")
    assert list(f["ids"]) == [r["id"] for r in m]
    scores = {"videophy2": model["pc"]}
    signals = {"generator": np.tile([1, -1], 224), **model}
    features = {"dino": f["dino"].astype(float)}
    probe = np.load("phyprobe480.npz") if size == 480 else f
    assert np.array_equal(probe["ids"], f["ids"])
    if "phy_raw" in probe:
        features["pe"] = probe["pe"].astype(float)
        signal = 1 - np.clip(probe["phy_raw"], 0, 1)
        signals["phyprobe"] = signal
        scores.update(phyprobe=signal, blend=(signal + model["pc"]) / 2)
    kernels = {name: np.outer(s, s[:128]) for name, s in signals.items()}
    kernels.update(features)
    actions = np.array([source[row["url"]]["action"] for row in m[::2]])
    return refs.reshape(-1, 2), kernels, {k: v.reshape(-1, 2) for k, v in scores.items()}, actions


def clip_ids(pairs):
    return (2 * pairs[:, None] + np.arange(2)).ravel()


def normalize(block, rows, train):
    # Center the kernel and normalize each block's total variance on training rows.
    matrix = block[np.ix_(rows, train)]
    base = block[np.ix_(train, train)]
    var = base.diagonal().mean() - base.mean()
    if var <= 1e-12:
        return np.zeros_like(matrix)
    return (matrix - matrix.mean(axis=1, keepdims=True) - base.mean(axis=0) + base.mean()) / var


def paths(kernels, targets, fit, score):
    train = clip_ids(fit)
    seen = clip_ids(score)
    both = np.r_[train, seen]
    K = sum(normalize(block, both, train) for block in kernels.values())
    return solve(K, targets[train]).reshape(len(LAMBDAS), len(score), 2, targets.shape[1])


def solve(K, y):
    n = len(y)
    vals, base = eigh(K[:n])
    mean = y.mean(axis=0)
    coords = base.T @ (y - mean)
    z = K[n:] @ base
    return np.array([mean + z @ (coords / (np.maximum(vals, 0) + lam)[:, None]) for lam in LAMBDAS])


def fit_model(kernels, labels, dev, test):
    all_y = np.stack(list(labels.values()), axis=-1)
    # Only source-adaptation labels need be passed to this function.
    assert all_y.shape[:2] == (64, 2)
    targets = all_y.reshape(128, -1)
    loss = np.zeros((len(LAMBDAS), len(labels)))
    for k in range(4):
        split = dev % 4 == k
        ix = dev[split]
        pred = paths(kernels, targets, dev[~split], ix)
        gap = pred[:, :, 0] - pred[:, :, 1]
        loss += np.sum((gap - (all_y[ix, 0] - all_y[ix, 1])) ** 2, axis=1)
    choice = loss.argmin(axis=0)
    output = paths(kernels, targets, dev, test)
    return {name: output[c, :, :, j] for j, (name, c) in enumerate(zip(labels, choice))}, dict(
        zip(labels, LAMBDAS[choice])
    )


def preference(pred):
    diff = pred[..., 0] - pred[..., 1]
    return np.where(np.abs(diff) < 1e-9, 0.5, (diff > 0).astype(float))


def utility(y, p):
    return p * y[:, 0] + (1 - p) * y[:, 1]


def accuracy(y, p):
    truth = preference(y)
    return truth * p + (1 - truth) * (1 - p)


def summarize(y, p):
    value = utility(y, p)
    untied = y[:, 0] != y[:, 1]
    return {
        "selected_pc": float(value.mean()),
        "mean_regret": float((y.max(axis=1) - value).mean()),
        "pair_accuracy": float(accuracy(y, p)[untied].mean()),
        "wan_share": float(p.mean()),
    }


def spearman(y, p):
    return {
        g: float(spearmanr(y[:, i], p[:, i]).statistic) if np.std(p[:, i]) > 1e-8 else None
        for i, g in enumerate(("wan", "ray2"))
    }


def diff_summary(d, ix):
    boot = np.nanmean(d[ix], axis=1)
    return [float(np.nanmean(d)), *np.nanquantile(boot, [0.025, 0.975])]


def compare(y, p, q, ix):
    gain = utility(y, p) - utility(y, q)
    delta = accuracy(y, p) - accuracy(y, q)
    delta[y[:, 0] == y[:, 1]] = np.nan
    return {"selected_pc": diff_summary(gain, ix), "pair_accuracy": diff_summary(delta, ix)}


def sample_stats(y):
    return {
        "prompts": len(y),
        "wan_higher": int(np.sum(y[:, 0] > y[:, 1])),
        "ray2_higher": int(np.sum(y[:, 0] < y[:, 1])),
        "ties": int(np.sum(y[:, 0] == y[:, 1])),
        "pc_counts": {
            g: np.bincount(y[:, i].astype(int), minlength=6)[1:].tolist()
            for i, g in enumerate(("wan", "ray2"))
        },
    }


def targets(y, scores):
    labels = {
        "ordinal": (y[DEV] - 1) / 4,
        "binary": (y[DEV] >= 4).astype(float),
        "ternary": np.where(y[DEV] >= 4, 1.0, np.where(y[DEV] <= 2, 0.0, 0.5)),
    }
    labels.update({"teacher_" + k: v[DEV] for k, v in scores.items()})
    return labels


def baselines(y, scores, dev, test):
    fixed = {
        "wan": np.tile([1.0, 0.0], (len(y), 1)),
        "ray2": np.tile([0.0, 1.0], (len(y), 1)),
        **scores,
    }
    # Tie in measured calibration utility broken by insertion order, no test information.
    best = max(fixed, key=lambda k: utility(y[dev], preference(fixed[k][dev])).mean())
    chosen = {"incumbent": best}
    out = {k: v[test] for k, v in fixed.items()}
    out["incumbent"] = fixed[best][test]
    out["random"] = np.full((len(test), 2), 0.5)
    out["historical"] = np.tile(y[dev].mean(axis=0), (len(test), 1))
    for k, v in scores.items():
        out["bias_" + k] = v[test] + ((y[dev] - 1) / 4 - v[dev]).mean(axis=0)
        out["constant_" + k] = np.tile(v[dev].mean(axis=0), (len(test), 1))
    return out, chosen


def two_stage(y, kernels, scores, labels):
    rng = np.random.default_rng(591)
    result = {}
    for rep in range(400):
        dev = rng.choice(DEV, len(DEV))
        test = rng.choice(TEST, len(TEST))
        out, _ = baselines(y, scores, dev, test)
        pred, _ = fit_model(kernels, labels, dev, test)
        out.update(pred)
        base = utility(y[test], preference(out["ordinal"]))
        for name, v in out.items():
            result.setdefault(name, []).append(
                float((base - utility(y[test], preference(v))).mean())
            )
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in result.items()}


def paired_fit(kernels, y):
    blocks = {}
    for name, K in kernels.items():
        blocks[name] = K[::2, ::2] + K[1::2, 1::2] - K[1::2, ::2] - K[::2, 1::2]
    target = y[DEV, 0] - y[DEV, 1]

    def path(a, b):
        K = sum(normalize(v, np.r_[a, b], a) for v in blocks.values())
        return solve(K, target[a, None])[:, :, 0]

    err = np.zeros(len(LAMBDAS))
    for k in range(4):
        val = DEV[DEV % 4 == k]
        preds = path(DEV[DEV % 4 != k], val)
        err += np.sum((preds - target[val]) ** 2, axis=1)
    gap = path(DEV, TEST)[err.argmin()]
    return preference(np.c_[gap, np.zeros_like(gap)])


def rating_metrics(ref, pred):
    pc = 1 + 4 * np.clip(pred, 0, 1)
    rounded = np.rint(pc)
    return {
        "mae": float(np.abs(pc - ref).mean()),
        "rounded_accuracy": float((ref == rounded).mean()),
        "binary_agreement": float(((ref >= 4) == (rounded >= 4)).mean()),
    }


def spearman_diff(ref, h, comp, ix):
    def ranks(v):
        r = rankdata(v[ix], axis=1)
        r -= r.mean(axis=1, keepdims=True)
        return r / np.sqrt((r * r).sum(axis=1, keepdims=True))

    observed = np.array(list(spearman(ref, h).values())) - np.array(
        list(spearman(ref, comp).values())
    )
    boot = (ranks(ref) * (ranks(h) - ranks(comp))).sum(axis=1)
    return dict(
        zip(
            ["wan", "ray2"],
            np.vstack([observed, np.quantile(boot, [0.025, 0.975], axis=0)]).T.tolist(),
        )
    )


def residual_update(kernels, prior, labels):
    target = labels - prior[DEV]
    gap = target[:, 0] - target[:, 1]
    loss = np.zeros(len(LAMBDAS))
    y = target.reshape(128, 1)
    for k in range(4):
        a, b = DEV[DEV % 4 != k], DEV[DEV % 4 == k]
        p = paths(kernels, y, a, b)[:, :, :, 0]
        loss += ((p[:, :, 0] - p[:, :, 1] - gap[b]) ** 2).sum(axis=1)
    if (gap @ gap) <= loss.min():
        return prior[TEST], None
    best = np.argmin(loss)
    return prior[TEST] + paths(kernels, y, DEV, TEST)[best, :, :, 0], LAMBDAS[best]


def policies(y, kernels, scores, labels):
    pred, penalties = fit_model(kernels, labels, DEV, TEST)
    out, notes = baselines(y, scores, DEV, TEST)
    out.update(pred)
    ordinal = {"ordinal": labels["ordinal"]}
    subsets = {
        "score_only": {k: v for k, v in kernels.items() if k not in ("dino", "pe")},
        "without_id": {k: v for k, v in kernels.items() if k != "generator"},
    }
    for k, subset in subsets.items():
        vals, coeffs = fit_model(subset, ordinal, DEV, TEST)
        out[k] = vals["ordinal"]
        penalties[k] = coeffs["ordinal"]
    if "blend" in scores:
        out["residual"], penalties["residual"] = residual_update(
            kernels, scores["blend"], labels["ordinal"]
        )
    return out, penalties, notes


def compare_resolutions(y, high, high_scores, indices):
    old_ref, kernels, old_scores, _ = load(224)
    assert np.array_equal(y, old_ref)
    labels = targets(y, old_scores)
    old, _, _ = policies(y, kernels, old_scores, labels)
    previous = {key: preference(val) for key, val in old.items()}
    ref = y[TEST]
    groups = {}
    for name in (
        "phyprobe",
        "blend",
        "incumbent",
        "ordinal",
        "binary",
        "ternary",
        "teacher_phyprobe",
        "teacher_blend",
        "residual",
    ):
        left = previous[name]
        right = high[name]
        d = utility(ref, right) - utility(ref, left)
        groups[name] = {
            "changed_choices": int((right != left).sum()),
            "higher_selected_pc": int((d > 0).sum()),
            "lower_selected_pc": int((d < 0).sum()),
            **compare(ref, right, left, indices),
        }
    lo = old_scores["phyprobe"][TEST]
    hi = high_scores["phyprobe"][TEST]
    scalar = {
        "mean_at_224": float(lo.mean()),
        "mean_at_480": float(hi.mean()),
        "mae_between_scales": float(np.abs(lo - hi).mean()),
        "pearson_between_scales": float(np.corrcoef(lo.ravel(), hi.ravel())[0, 1]),
        "pearson_to_human_224": float(np.corrcoef(lo.ravel(), ref.ravel())[0, 1]),
        "pearson_to_human_480": float(np.corrcoef(hi.ravel(), ref.ravel())[0, 1]),
        "mae_change_pc_units": diff_summary(
            (np.abs(1 + 4 * hi - ref) - np.abs(1 + 4 * lo - ref)).mean(axis=1), indices
        ),
    }
    gain_lo = utility(ref, previous["ordinal"]) - utility(ref, previous["blend"])
    gain_hi = utility(ref, high["ordinal"]) - utility(ref, high["blend"])
    return {
        "phyprobe_scalar": scalar,
        "policies": groups,
        "change_in_ordinal_gain_vs_blend": diff_summary(gain_hi - gain_lo, indices),
        "ordinal_480_vs_blend_224": compare(ref, high["ordinal"], previous["blend"], indices),
    }


def unlabeled_normalization(y, scores, ordinal, indices):
    # After observing that per-generator offsets explain most of the 480px
    # gain, test equalizing generator score means using only the 64 unlabeled pairs.
    pred = scores["blend"]
    centered = pred[TEST] - pred[DEV].mean(axis=0)
    report = {}
    for name, pair in {"center": centered, "standardize": centered / pred[DEV].std(axis=0)}.items():
        picks = preference(pair)
        report[name] = {
            "metrics": summarize(y[TEST], picks),
            "ordinal_gain": compare(y[TEST], ordinal, picks, indices),
        }
    return report


def main(size=224):
    y, kernels, scores, actions = load(size)
    labels = targets(y, scores)
    out, penalties, notes = policies(y, kernels, scores, labels)
    choices = {k: preference(v) for k, v in out.items()}
    choices["pairwise"] = paired_fit(kernels, y)
    rng = np.random.default_rng(12)
    shuffles = {str(i): labels["ordinal"][rng.permutation(len(DEV))] for i in range(100)}
    shuffled, _ = fit_model(kernels, shuffles, DEV, TEST)
    choices["shuffle"] = np.mean([preference(v) for v in shuffled.values()], axis=0)
    yy = y[TEST]
    ix = np.random.default_rng(43).integers(len(TEST), size=(5000, len(TEST)))
    metrics = {k: summarize(yy, v) for k, v in choices.items()}
    for k, v in out.items():
        metrics[k]["spearman"] = spearman(yy, v)
    intervals = {
        k: compare(yy, choices["ordinal"], v, ix) for k, v in choices.items() if k != "ordinal"
    }
    result = {
        "adaptation": sample_stats(y[DEV]),
        "test": sample_stats(yy),
        "selected_from_64": notes,
        "penalties": penalties,
        "results": metrics,
        "ordinal_gain": intervals,
    }
    if "blend" in choices:
        result["versus_blend"] = {
            k: compare(yy, choices[k], choices["blend"], ix)
            for k in ("residual", "bias_blend", "without_id", "binary", "ternary")
        }
    result["ratings"] = {
        name: rating_metrics(yy, out[name]) for name in list(scores) + ["ordinal", "score_only"]
    }
    result["rho_delta"] = {
        name: spearman_diff(yy, out["ordinal"], out[name], ix[:2000]) for name in scores
    }
    not_tied = yy[:, 0] != yy[:, 1]
    result["strict"] = {
        name: {
            "strict_accuracy": float((pred[not_tied] == preference(yy)[not_tied]).mean()),
            "predicted_ties": int((pred[not_tied] == 0.5).sum()),
        }
        for name, pred in choices.items()
        if name not in ("shuffle", "random")
    }
    result["two_stage_intervals"] = two_stage(y, kernels, scores, labels)
    fresh = ~np.isin(actions[TEST], actions[DEV])
    result["unseen_actions"] = {
        "count": int(fresh.sum()),
        "policies": {k: summarize(yy[fresh], v[fresh]) for k, v in choices.items()},
    }
    if size == 480:
        result["unlabeled_offsets"] = unlabeled_normalization(y, scores, choices["ordinal"], ix)
        result["compared_with_224"] = compare_resolutions(y, choices, scores, ix)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(224, 480), default=224)
    main(parser.parse_args().size)
