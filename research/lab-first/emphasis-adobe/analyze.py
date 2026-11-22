"""Train a listener-choice model on one click per utterance, test on fresh scripts."""

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from inputs import distribution, features, fold_masks, load, panel

SEED = 114420


def fit(x, target):
    # Per-token features plus a null option, a single set of shared coefficients.
    flat = x.reshape(-1, x.shape[-1])
    prior = flat.T @ target.flatten()

    def loss(b):
        z = (flat @ b).reshape(target.shape)
        high = z.max(1, keepdims=True)
        p = np.exp(z - high)
        total = p.sum(1, keepdims=True)
        value = np.sum(high + np.log(total)) - prior @ b + 2.5 * (b @ b)
        grad = flat.T @ (p / total).ravel() - prior + 5 * b
        return value, grad

    res = minimize(
        loss,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def predictions(rows, pool, draw, hold_model, quick, strong):
    x, raw = features(rows, strong)
    intended = np.eye(7)[rows["intended"]]
    cohort = np.array([f"{a}/{b}" for a, b in zip(rows["model"], rows["sentence"])])
    rng = np.random.default_rng(SEED + draw)
    # Uniform random valid donor independently at every training utterance.
    idx = np.argmax(np.where(pool >= 0, rng.random(pool.shape), -1), axis=1)
    clicks = np.eye(7)[pool[np.arange(len(x)), idx]]
    probs = defaultdict(lambda: np.full_like(intended, np.nan))
    probs.update(raw)
    probs["random"] = np.full_like(intended, 1 / 7)
    for train, test in fold_masks(rows, hold_model):
        train_only = x / np.maximum(np.sqrt((x[train] ** 2).mean((0, 1))), 1e-6)
        take = rng.choice(train, 320, replace=False)
        for n in [64, 256]:
            i = take[:n]
            shuffled = clicks[i].copy()
            for c in np.unique(cohort[i]):
                ids = cohort[i] == c
                shuffled[ids] = rng.permutation(shuffled[ids])
            ys = {
                "human": clicks[i],
                "specialist_labels": raw["blend3" if strong else "blend"][i],
            }
            if not quick:
                ys.update(requested_labels=intended[i], shuffled=shuffled)
            if strong and n == 256:
                ys["tempered_labels"] = raw["tempered"][i]
                if not quick:
                    for name in ["whi", "empha", "nwu"]:
                        ys[name + "_labels"] = raw[name][i]
            for method, labels in ys.items():
                b = fit(train_only[i], labels)
                probs[f"{method}{n}"][test] = softmax(train_only[test] @ b, axis=1)
        if not quick:
            mixed = raw["blend3" if strong else "blend"][take].copy()
            mixed[:64] = clicks[take[:64]]
            extra = {"human320": clicks[take], "human64_plus_auto256": mixed}
            if strong:
                alt = raw["tempered"][take].copy()
                alt[:64] = clicks[take[:64]]
                extra["human64_plus_tempered256"] = alt
            for name, labels in extra.items():
                b = fit(train_only[take], labels)
                probs[name][test] = softmax(train_only[test] @ b, axis=1)
    return probs


def measure(probs, rows, truth):
    i = np.arange(len(truth))
    target = rows["intended"]
    groups = rows["groups"]
    hit = truth[i, target][groups]
    out = {}
    for k, p in probs.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
        choice = p[i, target][groups]
        tied = choice == choice.max(1, keepdims=True)
        picked = (hit * tied).sum(1) / tied.sum(1)
        top = p == p.max(1, keepdims=True)
        agreement = (truth * top).sum(1) / top.sum(1)
        error = (p * p).sum(1) + 1 - 2 * (truth * p).sum(1)
        match = top[i, target] / top.sum(1)
        out[k] = np.column_stack(
            [
                picked,
                agreement[groups].mean(1),
                error[groups].mean(1),
                match[groups].mean(1),
            ]
        )
    # Direct absolute stress strength as a take score. Same lexical decision
    # as the corresponding forced word detector, so only column 0 changes.
    for name, vals in [("whi", rows["whi"]), ("empha", rows["empha"][:, :, 0])]:
        choice = vals[i, target][groups]
        tied = choice == choice.max(1, keepdims=True)
        scores = out[name + "_word"].copy()
        scores[:, 0] = (hit * tied).sum(1) / tied.sum(1)
        out[name + "_absolute"] = scores
    if "nwu" in probs:
        vals = {
            "nwu_absolute": rows["nwu"],
            "duration": rows["empha"][:, :, 3],
            "energy": rows["empha"][:, :, 4],
            "pitch": rows["pitch"][:, :, 0],
        }
        direct = {key: v[i, target][groups] for key, v in vals.items()}
        w = rows["whi"][i, target][groups]
        e = rows["empha"][:, :, 0][i, target][groups]
        u = direct["nwu_absolute"]

        def z(x):
            return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-10)

        direct["z2"] = (z(w) + z(e)) / 2
        direct["z3"] = (z(w) + z(e) + z(u)) / 3
        direct["z6"] = (
            z(w)
            + z(e)
            + z(u)
            + z(direct["duration"])
            + z(direct["pitch"])
            + z(direct["energy"])
        ) / 6
        for name, v in direct.items():
            mask = v == v.max(1, keepdims=True)
            out[name] = ((hit * mask).sum(1) / mask.sum(1))[:, None]
    return out


def report(values, rows):
    g = rows["groups"]
    length = rows["seconds"][g].max(1)
    model = rows["model"][g[:, 0]]
    script = rows["sentence"][g[:, 0]]
    masks = {
        "short": length < 3,
        "all": np.ones(len(g), bool),
        "under2": length < 2,
        "exact_transcripts": (length < 3) & (rows["cer"][g] == 0).all(1),
    }
    for m in np.unique(model):
        masks[m] = (length < 3) & (model == m)
    pairs = [
        ("human256", k)
        for k in [
            "whi",
            "whi_word",
            "whi_absolute",
            "empha",
            "empha_word",
            "empha_absolute",
            "blend",
            "blend_word",
            "specialist_labels256",
            "requested_labels256",
            "shuffled256",
            "human64",
            "random",
        ]
    ]
    pairs += [
        ("human64", "specialist_labels64"),
        ("human320", "human64"),
        ("human320", "human64_plus_auto256"),
        ("human320", "human64_plus_tempered256"),
    ]
    pairs.extend(
        [
            ("human256", k)
            for k in (
                "nwu",
                "nwu_word",
                "nwu_absolute",
                "blend3",
                "blend3_word",
                "tempered",
                "z2",
                "z3",
                "z6",
                "duration",
                "pitch",
                "energy",
                "whi_labels256",
                "empha_labels256",
                "nwu_labels256",
                "tempered_labels256",
            )
        ]
    )
    names = [
        "selected_command_hit",
        "match_listener",
        "perception_brier",
        "detector_matches_command",
    ]
    out = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        contexts, index = np.unique(script[mask], return_inverse=True)
        n = len(contexts)
        mult = np.random.default_rng(SEED + 10).multinomial(
            n, np.full(n, 1 / n), size=5000
        )
        w = mult[:, index].astype(float)
        w /= w.sum(1, keepdims=True)

        def summarize(x, mask=mask, w=w):
            m = x[mask]
            return dict(
                zip(
                    names,
                    np.vstack(
                        [m.mean(0), np.quantile(w @ m, [0.025, 0.975], axis=0)]
                    ).T.tolist(),
                )
            )

        out[name] = {
            "groups": int(mask.sum()),
            "scripts": n,
            "methods": {k: summarize(v) for k, v in values.items()},
            "contrasts": {
                f"{a} - {b}": summarize(values[a][:, : values[b].shape[1]] - values[b])
                for a, b in pairs
                if a in values and b in values
            },
        }
    return out


def run(args):
    rows = load(args.mode)
    values = defaultdict(list)
    for draw in range(args.draws):
        rng = np.random.default_rng(SEED + 10000 + draw)
        donor = panel(rows, rng)
        ratings = rows["ratings"]
        preds = predictions(
            rows, ratings[:, donor], draw, args.hold_model, args.quick, args.strong
        )
        truth = distribution(ratings[:, ~donor])
        for k, v in measure(preds, rows, truth).items():
            values[k].append(v)
    agg = {k: np.mean(v, axis=0) for k, v in values.items()}
    out = report(agg, rows)
    return {"arguments": vars(args), "results": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-model", action="store_true")
    ap.add_argument(
        "--mode",
        default="primary",
        choices=["primary", "blanks", "drop_worker", "strict"],
    )
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--quick", action="store_true")
    print(json.dumps(run(ap.parse_args()), indent=2))
