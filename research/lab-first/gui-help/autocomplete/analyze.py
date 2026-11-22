"""Does the recipient's first Tab response predict their later acceptance?"""

import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from autocomplete.sample import select


def proposal(row, qwen):
    return [
        qwen[row["idx"]],
        np.log1p(len(row["suggestion"])),
        np.log1p(row["suggestion"].count("\n")),
        np.log1p(len(row["prefix_code"])),
        np.log1p(len(row["suffix_code"])),
        ast.literal_eval(row["logprobs"])["mean"],
    ]


def weights(user, task):
    counts = Counter(zip(user, task, strict=True))
    tasks = Counter(u for u, _ in counts)
    weight = np.array(
        [1 / (counts[u, t] * tasks[u]) for u, t in zip(user, task, strict=True)]
    )
    return weight / weight.sum()


def donors(tutorials, features, train, test):
    """Match on generator, prefer shared context, then nearest margin & length."""
    x = StandardScaler().fit(features[train, :2]).transform(features[:, :2])
    matches = {}
    for u in test:
        user = tutorials[u]
        candidates = [j for j in train if tutorials[j]["model"] == user["model"]]
        shared = [
            j
            for j in candidates
            if all(user[k] == tutorials[j][k] for k in ["prefix_code", "suffix_code"])
        ]
        pool = np.array(shared or candidates)
        matches[u] = pool[np.square(x[pool] - x[u]).sum(1).argmin()]
    return matches


def one_hot(values):
    return (values[:, None] == np.unique(values)).astype(float)


def classifiers(first, rows, qwen, new_tasks):
    ids = sorted(first)
    tutorials = [first[uid] for uid in ids]
    source = np.array([r["model"] for r in tutorials])
    tutorial_bit = np.array([int(r["accepted"]) for r in tutorials])
    early = np.array([proposal(r, qwen) for r in tutorials])
    user = np.array([ids.index(r["programmer_id"]) for r in rows])
    task = np.array([r["task_name"] for r in rows])
    family = np.array(
        ["table_transform" if t.startswith("table_transform_") else t for t in task]
    )
    y = np.array([int(r["accepted"]) for r in rows])
    assert all(r["model"] == source[u] for r, u in zip(rows, user, strict=True))

    # Features known at the time of offering the current suggestion.
    prior = one_hot(source)[user]
    if not new_tasks:
        prior = np.column_stack((prior, one_hot(task)))
    content = np.array([proposal(r, qwen) for r in rows])
    ordinal = np.log1p([r["ordinal"] for r in rows])
    q_only = np.column_stack((prior, content[:, 0]))
    context = np.column_stack((prior, content, ordinal, early[user]))
    history = np.array(
        [[r["warm_yes"] / r["warm_n"], np.log1p(r["warm_n"])] for r in rows]
    )
    warm = np.column_stack((context, history))
    groups = family if new_tasks else np.zeros(len(rows))
    pred = defaultdict(lambda: np.full(len(rows), np.nan))
    matched = {}
    exact = []
    for known, new in StratifiedKFold(5, shuffle=True, random_state=5632).split(
        ids, source
    ):
        donor = donors(tutorials, early, known, new)
        matched.update(donor)
        is_new = np.isin(user, new)
        for g in np.unique(groups):
            test = is_new & (groups == g)
            if not test.any():
                continue
            train = ~is_new
            if new_tasks:
                train &= groups != g
            assert not (set(user[train]) & set(user[test]))
            if new_tasks:
                assert not (set(family[train]) & set(family[test]))
            w = weights(user[train], task[train])
            pred["prevalence"][test] = w @ y[train]
            swapped = [tutorial_bit[donor[u]] for u in user[test]]
            for name, x in [
                ("prior", prior),
                ("qwen", q_only),
                ("context", context),
                ("history", warm),
            ]:
                scaler = StandardScaler().fit(x[train], sample_weight=w)
                tr = scaler.transform(x[train])
                te = scaler.transform(x[test])
                fit = LogisticRegression(C=0.1, max_iter=500, tol=1e-8)
                fit.fit(tr, y[train], sample_weight=w * train.sum())
                pred[name][test] = fit.predict_proba(te)[:, 1]
                if name in ("context", "history"):
                    fit.fit(
                        np.column_stack((tr, tutorial_bit[user[train]])),
                        y[train],
                        sample_weight=w * train.sum(),
                    )
                    for label, bit in [
                        ("own", tutorial_bit[user[test]]),
                        ("other", swapped),
                    ]:
                        pred[f"{name}_{label}"][test] = fit.predict_proba(
                            np.column_stack((te, bit))
                        )[:, 1]
    assert np.isfinite(np.stack(list(pred.values()))).all()
    for u in range(len(ids)):
        exact.append(
            all(
                tutorials[u][k] == tutorials[matched[u]][k]
                for k in ["prefix_code", "suffix_code"]
            )
        )
    return user, task, family, y, tutorial_bit[user], pred, np.array(exact)


def precision(y, prob, weight):
    """Weighted precision in top 20%, splitting any cutoff tie proportionately."""
    order = np.argsort(-prob)
    cutoff = prob[order[np.searchsorted(np.cumsum(weight[order]), 0.2)]]
    keep = prob > cutoff
    eq = prob == cutoff
    return (
        weight[keep] @ y[keep]
        + (0.2 - weight[keep].sum()) * np.average(y[eq], weights=weight[eq])
    ) / 0.2


def interval(delta, user, family, w):
    """Paired two-way cluster bootstrap over recipients and task families."""
    rng = np.random.default_rng(797)
    users, uid = np.unique(user, return_inverse=True)
    families, fid = np.unique(family, return_inverse=True)
    shape = len(users), len(families)
    val, den = np.zeros(shape), np.zeros(shape)
    np.add.at(val, (uid, fid), w * delta)
    np.add.at(den, (uid, fid), w)
    left = rng.multinomial(shape[0], np.ones(shape[0]) / shape[0], 5000)
    right = rng.multinomial(shape[1], np.ones(shape[1]) / shape[1], 5000)
    samples = ((left @ val) * right).sum(1) / ((left @ den) * right).sum(1)
    return {
        "difference": float(w @ delta),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def report(user, task, family, y, bit, pred, exact):
    w = weights(user, task)
    loss = {k: (y - s) ** 2 for k, s in pred.items()}
    effects = {}
    for ref in ("context", "history"):
        for baseline in [ref, ref + "_other"]:
            value = loss[ref + "_own"] - loss[baseline]
            effects[f"{ref}_own_minus_{baseline}"] = interval(value, user, family, w)
    by_bit = {}
    for v in (0, 1):
        mask = bit == v
        by_bit[v] = {
            "users": len(np.unique(user[mask])),
            "later_rate": float(np.average(y[mask], weights=w[mask])),
        }
    return {
        "n_users": len(np.unique(user)),
        "n_tasks": len(np.unique(task)),
        "n_families": len(np.unique(family)),
        "n_user_tasks": len(set(zip(user, task, strict=True))),
        "n_offers": len(y),
        "n_accepted": int(y.sum()),
        "weighted_prevalence": float(w @ y),
        "tutorial": by_bit,
        "matched_prefix_suffix": int(exact.sum()),
        "metrics": {
            k: {
                "brier": float(w @ loss[k]),
                "precision_at_20pct": float(precision(y, s, w)),
            }
            for k, s in pred.items()
        },
        "effects": effects,
    }


def main(folder, margins):
    first, rows = select(folder)
    records = [json.loads(line) for line in Path(margins).read_text().splitlines()]
    qwen = dict(records)
    assert len(records) == len(qwen)
    assert set(qwen) == {r["idx"] for r in list(first.values()) + rows}
    assert np.isfinite(list(qwen.values())).all()
    out = {
        k: report(*classifiers(first, rows, qwen, new))
        for k, new in [("fresh_users_and_tasks", True), ("fresh_users", False)]
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
