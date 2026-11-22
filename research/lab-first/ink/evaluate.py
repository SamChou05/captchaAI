"""Locked-label recognition on new contributors after equal-size real or synthetic additions."""

import json
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from generate import REGIMES, load, matrix
from prepare import ALPHABETS, WORK

REPEATS = 40
EXPAND = 16
RIDGE = 0.1


def grid_weights(traces, bins, sd):
    a = np.linspace(-1, 1, bins)
    loc = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)
    diff = traces[:, :, None, :] - loc
    return np.exp(-np.sum(diff * diff, axis=-1) / (2 * sd * sd))


def represent(points):
    masks = []
    directions = []
    # Raster occupancy and a spatial histogram of unsigned local directions.
    canonical = np.array([[1, 0], [0, 1], [0.707, 0.707], [0.707, -0.707]])
    for start in range(0, len(points), 48):
        xy = points[start : start + 48]
        masks.append(grid_weights(xy, 12, 0.13).max(1))
        step = np.diff(xy, axis=1)
        speed = np.linalg.norm(step, axis=-1, keepdims=True)
        orientations = ((step / (speed + 1e-8)) @ canonical.T) ** 4
        spatial = grid_weights((xy[:, :-1] + xy[:, 1:]) / 2, 6, 0.26)
        directions.append((spatial.transpose(0, 2, 1) @ orientations).reshape(len(xy), -1))
    path = points.reshape(len(points), -1)
    result = []
    for feat in [path, np.vstack(masks), np.vstack(directions)]:
        result.append((feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)).astype(np.float32))
    return result


def kernel(features):
    # Mean of 3 radial basis kernels on unit-normalized features.
    K = 0
    for f in features:
        K = K + np.exp(3 * (f @ f.T - 1)) / len(features)
    return K.astype(float)


def bootstrap(values, writer):
    _, inv = np.unique(writer, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=values)
    rng = np.random.default_rng(224)
    people = rng.integers(len(sums), size=(4000, len(sums)))
    estimates = sums[people].sum(1) / counts[people].sum(1)
    return (100 * np.percentile(estimates, [2.5, 97.5])).tolist()


def contrast(a, b, writer):
    change = a.mean(0) - b.mean(0)
    return dict(
        percentage_points=100 * change.mean(),
        interval=bootstrap(change, writer),
        draw_sd_pp=100 * np.std(a.mean(1) - b.mean(1)),
    )


def describe(recs):
    times = [r["duration_ms"] for r in recs if r["points"] and r["duration_ms"] is not None]
    return dict(
        saved=len(recs),
        one_stroke=sum(r["strokes"] == 1 for r in recs),
        at_most_two=sum(r["strokes"] <= 2 for r in recs),
        p10_median_p90_one_stroke_ms=np.percentile(times, [10, 50, 90]).tolist() if times else None,
    )


def factor(K):
    return cho_factor(K + RIDGE * np.eye(len(K)), check_finite=False)


def update(K, Y, initial):
    # Exact kernel ridge retraining by Schur complement when adding a few rows.
    # Output base logits for all rows and the residual kernel for updates.
    G = factor(K[np.ix_(initial, initial)])
    M = K[:, initial]
    score = M @ cho_solve(G, Y[initial], check_finite=False)
    covariance = K - M @ cho_solve(G, M.T, check_finite=False)
    return score, covariance


def augment_score(score, P, Y, add, test):
    beta = cho_solve(factor(P[np.ix_(add, add)]), Y[add] - score[add], check_finite=False)
    return score[test] + P[np.ix_(test, add)] @ beta


def pool_draw(available, y, nlabels, rng):
    return np.array([rng.choice(available[y[available] == j], 5, replace=False) for j in range(nlabels)])


def diversity(records, labels, score, P, Y, test):
    # Two samples from one writer vs one from each of two writers. Include
    # both swaps so the two conditions contain identical marginal traces.
    slots = []
    for label in labels:
        pairs = {}
        for i, r in enumerate(records):
            if r["label"] == label and r["role"] in ("donor", "second"):
                pairs.setdefault(r["writer"], {})[r["session"]] = i
        slots.append(np.array([[rows[1], rows[2]] for rows in pairs.values() if len(rows) == 2]))
    assert min(map(len, slots)) >= 2
    rng = np.random.default_rng(8831)
    same = []
    distinct = []
    truth = Y[test].argmax(1)

    def predict(a, b):
        return augment_score(score, P, Y, np.r_[a, b], test).argmax(1) == truth

    for draw in range(REPEATS):
        selected = np.stack([pool[rng.choice(len(pool), 2, replace=False)] for pool in slots])
        w1_s1, w1_s2, w2_s1, w2_s2 = selected.reshape(len(labels), 4).T
        same.append(0.5 * predict(w1_s1, w1_s2) + 0.5 * predict(w2_s1, w2_s2))
        distinct.append(0.5 * predict(w1_s1, w2_s2) + 0.5 * predict(w2_s1, w1_s2))
    return np.array(same), np.array(distinct)


def run(name, regime, use_model, start="expanded"):
    labels, allrows = load(name)
    tests = ["test"] if name == "uji" else ["fold" + str(j) for j in range(1, 5)]
    all_eval = [r for r in allrows if r["role"] in tests]
    records = [
        r for r in allrows if r["points"] and r["role"] in REGIMES[regime] + ["donor", "second"] + tests
    ]
    x, y = matrix(records, labels)
    roles = np.array([r["role"] for r in records])
    idx = np.arange(len(roles))
    base = idx[np.isin(roles, REGIMES[regime])]
    n = len(labels)
    expanded = {}
    pools = {}
    with np.load(WORK / f"{name}_{regime}.npz") as z:
        for typ in ["flow", "elastic"]:
            more = z["y"]
            numbers = np.arange(len(more)) + len(y)
            by_class = numbers.reshape(n, -1)
            assert np.array_equal(more, np.repeat(np.arange(n), by_class.shape[1]))
            expanded[typ] = by_class[:, :EXPAND].ravel()
            pools[typ] = by_class[:, EXPAND:].ravel()
            x = np.concatenate([x, z[typ]])
            y = np.r_[y, more]
    K = kernel(represent(x))
    external = {}
    if use_model:
        from comer import features

        centered, external["comer_direct"] = features(x, base, labels)
        pretrained_kernel = kernel(centered)
        K = 0.5 * K + 0.5 * pretrained_kernel
    Y = np.eye(n)[y]
    init = base
    for typ in ["elastic", "flow"]:
        if start in ("expanded", typ):
            init = np.r_[init, expanded[typ]]
    score, P = update(K, Y, init)
    plain = K[:, base] @ cho_solve(factor(K[np.ix_(base, base)]), Y[base])
    automated = dict(plain=plain, expanded=score, **external)
    for kind in ("elastic", "flow"):
        subset = np.r_[base, expanded[kind]]
        automated[kind + "_only"] = K[:, subset] @ cho_solve(factor(K[np.ix_(subset, subset)]), Y[subset])
    target_ids = np.concatenate([idx[roles == v] for v in tests])
    writer = [records[i]["writer"] for i in target_ids]
    truth = y[target_ids]
    fits = {name: (p[target_ids].argmax(1) == truth)[None, :] for name, p in automated.items()}
    outputs = {f"{kind}{size}": [] for kind in ["real", "elastic", "flow"] for size in [1, 5]}
    outputs["recognized_real5"] = []
    outputs["random_retained5"] = []
    retained = []
    retain_rng = np.random.default_rng(57201)
    real_rng = np.random.default_rng(782)
    syn_rng = np.random.default_rng(831)
    donors_per_addition = []
    verified = False
    for block in tests:
        test = idx[roles == block]
        donors = idx[np.isin(roles, tests + ["donor"]) & (roles != block)]
        tst_writers = {records[i]["writer"] for i in test}
        assert not tst_writers & {records[i]["writer"] for i in np.r_[base, donors]}
        assert not {records[i]["writer"] for i in base} & {records[i]["writer"] for i in donors}
        for kind, pool in [("real", donors), *pools.items()]:
            correct = {1: [], 5: []}
            checked, random_retained = [], []
            for draw in range(REPEATS):
                chosen = pool_draw(pool, y, n, real_rng if kind == "real" else syn_rng)
                if kind == "real":
                    donors_per_addition.append(len({records[i]["writer"] for i in chosen.ravel()}))
                    keep = score[chosen].argmax(-1) == y[chosen]
                    retained.append(keep.mean())
                    rand = np.argsort(retain_rng.random(keep.shape), axis=1) < keep.sum(1, keepdims=True)
                    for hit, mask in [(checked, keep), (random_retained, rand)]:
                        pred = augment_score(score, P, Y, chosen[mask], test)
                        hit.append(pred.argmax(1) == y[test])
                for k in (1, 5):
                    subset = chosen[:, :k].ravel()
                    pred = augment_score(score, P, Y, subset, test)
                    if not verified:
                        joint = np.r_[init, subset]
                        direct = K[np.ix_(test, joint)] @ cho_solve(
                            factor(K[np.ix_(joint, joint)]), Y[joint]
                        )
                        assert np.allclose(pred, direct, atol=1e-5)
                        verified = True
                    correct[k].append(pred.argmax(1) == y[test])
            if kind == "real":
                outputs["recognized_real5"].append(np.stack(checked))
                outputs["random_retained5"].append(np.stack(random_retained))
            for k in (1, 5):
                outputs[kind + str(k)].append(np.stack(correct[k]))
    fits.update({k: np.concatenate(p, axis=1) for k, p in outputs.items()})
    if name == "uji":
        fits["same_writer2"], fits["distinct_writer2"] = diversity(records, labels, score, P, Y, target_ids)
    accuracy = {k: 100 * p.mean() for k, p in fits.items()}
    contrasts = {}
    for size in ("1", "5"):
        for k in ["plain", "expanded", "elastic" + size, "flow" + size]:
            contrasts["real" + size + " vs " + k] = contrast(fits["real" + size], fits[k], writer)
    if name == "uji":
        contrasts["two distinct vs same"] = contrast(fits["distinct_writer2"], fits["same_writer2"], writer)
    for k in ("random_retained5", "real5"):
        contrasts["recognized_real5 vs " + k] = contrast(fits["recognized_real5"], fits[k], writer)
    synth_checks = {
        k: dict(n=len(pool), known_key_pct=100 * np.mean(score[pool].argmax(1) == y[pool]))
        for k, pool in pools.items()
    }
    by_symbol = {}
    for j, label in enumerate(labels):
        mask = truth == j
        by_symbol[label] = dict(
            **describe([r for r in all_eval if r["label"] == label]),
            recognized_by_expanded=int(fits["expanded"][0, mask].sum()),
            mean_accuracy_with_real5_pct=100 * fits["real5"][:, mask].mean(),
        )
    strata = {}
    if name == "math":
        ambiguous = np.isin(np.array(labels)[truth], [chr(92) + "alpha", chr(92) + "propto"])
        for tag, mask in [("alpha_propto", ambiguous), ("other", ~ambiguous)]:
            strata[tag] = dict(
                n=int(mask.sum()),
                accuracy_pct={
                    k: 100 * p[:, mask].mean()
                    for k, p in fits.items()
                    if k in ("expanded", "real5", "flow5")
                },
                real5_vs_flow5=contrast(
                    fits["real5"][:, mask], fits["flow5"][:, mask], np.asarray(writer)[mask]
                ),
            )
    eval_pixels = {x[i].tobytes() for i in target_ids}
    shared = sum(x[i].tobytes() in eval_pixels for i in base)
    errors = score[target_ids].argmax(1)
    confusion = np.bincount(n * truth + errors, minlength=n * n).reshape(n, n)
    np.fill_diagonal(confusion, 0)
    errors = {labels[i] + " -> " + labels[j]: int(confusion[i, j]) for i, j in zip(*np.nonzero(confusion))}
    first = np.array([records[i]["session"] == 1 for i in target_ids])
    return dict(
        strata=strata,
        google_timing={
            k: describe([r for r in records if r["role"] == "google" and r["label"] == k])
            for k in (chr(92) + "alpha", chr(92) + "infty")
            if k in labels
        },
        incorrect=errors,
        retained_fraction=np.mean(retained),
        first_session_saved=sum(r["session"] == 1 for r in all_eval),
        first_session_one_stroke=int(first.sum()),
        first_session_recognized=int(fits["expanded"][0, first].sum()),
        test=describe(all_eval),
        one_stroke_test_users=len(set(writer)),
        labels=n,
        base={role: int((roles == role).sum()) for role in REGIMES[regime]},
        overlap_normalized_paths=shared,
        base_extra_generated=len(init) - len(base),
        median_writers_per_real5_set=float(np.median(donors_per_addition)),
        accuracy_pct=accuracy,
        paired_contrasts=contrasts,
        synthetic_key=synth_checks,
        per_symbol=by_symbol,
    )


def main():
    out = {}
    sensitivity = "--sensitivity" in sys.argv
    model = "--shape-only" not in sys.argv
    for name in ALPHABETS:
        for regime in REGIMES:
            if sensitivity:
                for initial in ["plain", "elastic", "flow"]:
                    stats = run(name, regime, model, start=initial)
                    out[name + "_" + regime + "_" + initial] = {
                        k: stats[k] for k in ["accuracy_pct", "paired_contrasts"]
                    }
                continue
            out[name + "_" + regime] = run(name, regime, model)
            print(name, regime, out[name + "_" + regime]["accuracy_pct"], flush=True)
    (
        WORK / ("sensitivity.json" if sensitivity else "results.json" if model else "shape_only.json")
    ).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
