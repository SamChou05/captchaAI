"""How does an individual score change a DPO-style within-prompt winner?"""

import itertools

import numpy as np
from common import (
    AXES,
    MODEL_NAMES,
    aggregate,
    bands_for,
    data_arrays,
    interval,
    predict,
    splits,
)


def arrangements(votes, same_source):
    """All source and target assignments, with disjoint people across those roles."""
    indices = []
    src = []
    dest = []
    weight = []
    for i, (v, w) in enumerate(zip(votes[::2], votes[1::2])):
        tmp = []
        for sv, sw, tv, tw in itertools.product(v, w, v, w):
            if same_source and sv != sw:
                continue
            if {sv, sw}.isdisjoint({tv, tw}):
                tmp.append(((v[sv], w[sw]), (v[tv], w[tw])))
        for probe, target in tmp:
            indices.append(i)
            src.append(probe)
            dest.append(target)
            weight.append(1.0 / len(tmp))
    return np.array(indices), np.array(src), np.array(dest), np.array(weight)


def delta(a):
    return a[::2] - a[1::2]


def evaluate(rows, same_source=False):
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["prompt"] == b["prompt"] and (a["gen"], b["gen"]) == ("veo", "wan")
    n = len(rows) // 2
    groups = np.array([r["group"] for r in rows[::2]])
    summary = {}
    problems = []
    total = 0
    for test, people in splits(rows):
        ids, source, target, weights = arrangements(people, same_source)
        te = test[::2][ids]
        tr = ~te
        assert set(ids[te]) == set(np.flatnonzero(test[::2]))
        total += te.sum()
        problems.append(len(set(ids[tr])))
        y = target.mean(2)
        margin = y[:, 0] - y[:, 1]
        actual = {}
        for a, value in {
            "veo": np.ones(n),
            "wan": -np.ones(n),
            "random": np.zeros(n),
        }.items():
            actual[a] = value[ids[te]]
        for name in MODEL_NAMES:
            values = np.stack([r[name] for r in rows])
            actual[name] = np.sign(delta(values.mean(axis=1))[ids[te]])
        actual["phyprobe"] = np.sign(
            delta(np.array([r["quality"] for r in rows]))[ids[te]]
        )
        ds = source[:, 0] - source[:, 1]
        actual["human_full"] = np.sign(ds[te].sum(1))
        for m, axis in enumerate(AXES):
            actual["human_" + axis] = np.sign(ds[te, m])
        for reader in ("answers", "replicate"):
            scores = np.stack([r[reader] for r in rows])
            actual[reader] = np.sign(delta(scores.mean(axis=1))[ids[te]])
        for view, include, codex in [
            ("external", False, True),
            ("all_model", True, False),
            ("rich", True, True),
        ]:
            x = delta(data_arrays(rows, include, codex))[ids]
            arms = {"": x, "_full": np.column_stack([x, ds.sum(1)])}
            for m, axis in enumerate(AXES):
                arms["_" + axis] = np.column_stack([x, ds[:, m]])
                arms["_" + axis + "_winner"] = np.column_stack([x, np.sign(ds[:, m])])
                arms["_" + axis + "_bit"] = np.column_stack(
                    [x, (source[:, 0, m] >= 4).astype(float) - (source[:, 1, m] >= 4)]
                )
                # One query only, conditioning its update on which side was queried.
                # Columns after existing features include side identity and signed observed rating.
                first = np.column_stack([x, np.ones(len(x)), source[:, 0, m] - 3])
                second = np.column_stack([x, -np.ones(len(x)), 3 - source[:, 1, m]])
                values = predict(
                    np.vstack([first, second]),
                    np.tile(margin, 2),
                    np.tile(weights * 0.5, 2),
                    np.tile(tr, 2),
                    np.tile(te, 2),
                )
                actual[view + "_" + axis + "_only1"] = (
                    np.sign(values).reshape(2, -1).mean(axis=0)
                )
            for arm, v in arms.items():
                actual[view + arm] = np.sign(predict(v, margin, weights, tr, te))
        for model, choice in actual.items():
            agreement = 0.5 + 0.5 * choice * np.sign(margin[te])
            score = y[te].mean(axis=1) + 0.5 * choice * margin[te]
            values = np.column_stack([agreement, score])
            if model not in summary:
                summary[model] = np.zeros((n, 2))
            summary[model] += aggregate(ids[te], weights[te], values, n)
    results = {
        "n": n,
        "valid_prompt_counts_train": problems,
        "test_permutations": int(total),
        "metrics": {},
    }
    matches = []
    for model in ["external", "all_model", "rich"]:
        matches.append((model + "_full", model))
        for axis in AXES:
            matches.extend(
                [
                    (model + "_" + axis + mode, model)
                    for mode in ("", "_bit", "_only1", "_winner")
                ]
            )
    fixed = list(MODEL_NAMES) + ["veo", "phyprobe"]
    for computer in fixed:
        matches.extend([("human_" + label, computer) for label in ["full", *AXES]])
    bootstrap = bands_for(groups)
    for j, name in enumerate(["preference_agreement", "selected_composite"]):
        rates = {k: round(float(x[:, j].mean()), 5) for k, x in summary.items()}
        gaps = {
            lhs + "_minus_" + rhs: interval(
                bootstrap, summary[lhs][:, j] - summary[rhs][:, j]
            )
            for lhs, rhs in matches
        }
        results["metrics"][name] = {"mean": rates, "differences": gaps}
    return results


def analysis(rows):
    paired = []
    for v, w in zip(rows[::2], rows[1::2]):
        if set(v["votes"]) & set(w["votes"]):
            paired.extend([v, w])
    return {"all": evaluate(rows), "same_source": evaluate(paired, True)}
