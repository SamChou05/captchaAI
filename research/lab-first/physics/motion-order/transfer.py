"""Train a small preference score on direct labels for distinct prompts."""

import numpy as np

from features import DRAWS, PAIRS, design, folds, ridge
from metrics import classify, difference, interval, means, sign, weights

CANDIDATES = (
    "codex",
    "qpair",
    "qwen_match",
    "qwen_match_both",
    "qwen_ends",
    "qevent_order",
    "qevent_graded",
    "event_order",
    "event_graded",
    "kling_ta",
    "mean",
)
TEACHERS = ("codex", "qpair", "qwen_match", "mean", "qevent_order", "qevent_graded")


def conflict(x):
    return (x["codex"] * x["qpair"]) < 0


def sample_labels(rng, x, y, ids, selected):
    true = y[ids, selected]
    shuffled = true.copy()
    for item in range(6):
        take = selected == item
        shuffled[take] = rng.permutation(true[take])
    return {
        "human": true,
        "shuffled": shuffled,
        **{name: x[name][ids, selected] for name in TEACHERS},
    }


def student(
    groups, x, y, budget, include_id=False, *, leave=None, only_conflicting=False
):
    n = len(groups)
    output = {}
    rng = np.random.default_rng(31589)
    features = design(x, identity=include_id)
    id_input = design(x, mode="identity")
    picks = np.stack([x[k] for k in CANDIDATES], axis=-1)
    permitted = np.array([leave is None or leave not in p for p in PAIRS])
    options = np.flatnonzero(permitted)
    hard = conflict(x)

    def put(k, value):
        if k not in output:
            output[k] = np.empty((DRAWS, n, 6))
        output[k][rnd, te] = value.reshape(len(te), 6)

    for tr, te in folds(groups):
        X = features[te].reshape(-1, features.shape[-1])
        if only_conflicting:
            tr = tr[hard[tr].any(axis=1)]
        for rnd in range(DRAWS):
            ids = rng.choice(tr, budget, replace=False)
            selected = rng.choice(options, len(ids))
            if only_conflicting:
                selected = np.array([rng.choice(np.flatnonzero(hard[i])) for i in ids])
            targets = sample_labels(rng, x, y, ids, selected)
            Y = np.stack(list(targets.values()), 1)
            pred = ridge(features[ids, selected], Y, X)
            for k, data in zip(targets, pred.T):
                put(k, data)
            ix = sign(picks[ids, selected])
            best = np.argmax((ix * y[ids, selected, None]).mean(0))
            put("selected", picks[te, :, best])
            if leave is None:
                src = ridge(
                    id_input[ids, selected], Y[:, 0], id_input[te].reshape(-1, 4)
                )
                put("identity_only", src)
                if not only_conflicting:
                    # Scale up supervision to all six comparisons within each of the same prompts.
                    sq = features[ids].reshape(-1, features.shape[-1])
                    teachers = {"human": y, **{k: x[k] for k in TEACHERS}}
                    target = np.column_stack(
                        [v[ids].ravel() for v in teachers.values()]
                    )
                    p = ridge(sq, target, X)
                    for name, data in zip(teachers, p.T):
                        put(name + "6", data)
    for k in CANDIDATES:
        output["raw_" + k] = x[k][None, :, :]
    return output


def summary(w, p, y, x):
    controls = [("human", k) for k in p if k != "human"]
    if "human6" in p:
        controls += [
            ("human6", k)
            for k in (
                "codex6",
                "qpair6",
                "mean6",
                "raw_codex",
                "raw_qpair",
                "qevent_graded6",
                "qevent_order6",
                "raw_qevent_graded",
            )
        ]
    strongest = x["qevent_graded"] * x["codex"] < 0
    subset = {}
    selected = [
        "human",
        "human6",
        "qevent_graded",
        "qevent_graded6",
        "codex",
        "codex6",
        "raw_codex",
        "raw_qevent_graded",
    ]
    rates = {k: classify(p[k], y).mean(axis=0) for k in selected if k in p}
    for k, v in rates.items():
        subset[k] = interval(w, v, strongest)
    for a, b in [
        ("human", "qevent_graded"),
        ("human6", "qevent_graded6"),
        ("human", "codex"),
        ("human6", "codex6"),
    ]:
        if a in rates and b in rates:
            subset[a + "−" + b] = interval(w, rates[a] - rates[b], strongest)
    return {
        "strongest_disagree": {"n": int(strongest.sum()), "agreement": subset},
        "scores": means(p, y, conflict(x)),
        "effects": difference(w, p, controls, y, conflict(x)),
    }


def study(groups, x, y):
    w = weights(groups)
    out = {}
    for source in (False, True):
        for count in (16, 64):
            p = student(groups, x, y, count, source)
            out[("with_id_" if source else "without_id_") + str(count)] = summary(
                w, p, y, x
            )
    c = conflict(x)
    good = c.any(axis=1)
    out["n_conflicting_labels"] = int(c.sum())
    out["n_conflicting_prompts"] = int(good.sum())
    if min(good[tr].sum() for tr, _ in folds(groups)) >= 16:
        hard = student(groups, x, y, 16, True, only_conflicting=True)
        out["conflict_only_16"] = summary(w, hard, y, x)
    return out


def generator_holdout(groups, x, y):
    # For each old match run two tests, withholding each model in turn from all training labels.
    stats = {}
    for model_id in range(4):
        p = student(groups, x, y, 64, False, leave=model_id)
        take = np.array([model_id in pair for pair in PAIRS])
        for name, score in p.items():
            success = classify(score, y).mean(0)
            if name not in stats:
                stats[name] = np.zeros_like(success)
            stats[name][:, take] += success[:, take] / 2
    w = weights(groups)
    return {
        "rates": {
            k: {
                "pair": round(float(v.mean()), 5),
                "decisive": round(float(v[y != 0].mean()), 5),
            }
            for k, v in stats.items()
        },
        "human_minus": {
            k: interval(w, stats["human"] - v) for k, v in stats.items() if k != "human"
        },
    }
