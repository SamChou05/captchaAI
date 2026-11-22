"""Train compact selectors on a few human or machine preferences, evaluate new requests."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from models import crossfit, data, interval, save, standardize

DRAWS = 100
SIZES = (1, 8, 32, 128)


def samples(problem):
    _, _, l, ids, family, _ = problem
    ok = np.isfinite(l["non_expert"][:, :, 0])
    rng = np.random.default_rng(1359)
    single = []
    paired = []
    for _ in range(DRAWS):
        chosen = []
        for name in np.unique(family):
            loc = np.flatnonzero(ids == name)
            candidates = list(combinations(loc, 2))
            used = set()
            for k in rng.permutation(len(candidates)):
                a, b = candidates[k]
                eligible = np.flatnonzero(ok[a] & ok[b])
                if a not in used and b not in used and len(eligible):
                    chosen.append((a, b, rng.choice(eligible)))
                    used.update([a, b])
        rng.shuffle(chosen)
        assert len(chosen) >= 133
        paired.append(np.array(chosen))
        single.append(
            np.array(
                [
                    (a, a, rng.choice(np.flatnonzero(ok[a])))
                    for a in rng.permutation(np.flatnonzero(ids == family))
                ]
            )
        )
    return {"scalar": single, "pair": paired}


def policy(features, t, labels, paired):
    if not paired:
        # Estimate the intercept by centering each draw; omitted constant
        # cancels when ranking the ten candidates.
        features = features - features.mean(1, keepdims=True)
        labels = labels - labels.mean(1, keepdims=True)
    a = features.swapaxes(1, 2)
    beta = np.linalg.solve(a @ features + np.eye(a.shape[1]), a @ labels)
    return t[None, :, :] @ beta


def best(scores, utility):
    choices = np.isclose(scores, scores.max(axis=1, keepdims=True))
    return ((utility[None, :, None, :] * choices).sum(1) / choices.sum(1)).mean(0)


def run():
    d = data()
    _, feat, l, ids, _, _ = d
    pools = samples(d)
    y = l["expert"].mean(1)
    reviewers = l["non_expert"]
    names = ["human", "qwen", "clap", "aes", "rich"]
    stats = defaultdict(list)
    for group, old, _, pred in crossfit(d):
        x = standardize(feat["compact"], old)
        test = ids == group
        baseline = np.stack([pred[k][test] for k in names[1:]], axis=1)
        base_score = best(baseline[None], y[test])
        for kind, sequences in pools.items():
            idx = np.stack([v[old[v[:, 0]]][:128] for v in sequences])
            i, j, r = idx.transpose(2, 0, 1)
            assert old[i].all() and old[j].all()
            a = x[i]
            val = np.stack([reviewers[i, r]] + [pred[k][i] for k in names[1:]], axis=2)
            if kind == "pair":
                a = a - x[j]
                right = np.stack(
                    [reviewers[j, r]] + [pred[k][j] for k in names[1:]], axis=2
                )
                val = np.sign(val - right)
            assert np.isfinite(val).all()
            labels = val.reshape(DRAWS, 128, -1)
            for n in SIZES:
                score = policy(a[:, :n], x[test], labels[:, :n], kind == "pair")
                chosen = best(score.reshape(DRAWS, 10, len(names), 2), y[test])
                stats[kind, n].append(np.concatenate([chosen, base_score], axis=0))
    report = {k: {} for k in pools}
    keys = names + ["direct_" + n for n in names[1:]]
    for (kind, n), vs in stats.items():
        result = {}
        for q, field in enumerate(["fit", "quality"]):
            arr = np.stack(vs)[:, :, q]
            result[field] = {
                "means": dict(zip(keys, arr.mean(0), strict=True)),
                "human_minus": {
                    name: interval(arr[:, 0] - arr[:, j])
                    for j, name in enumerate(keys)
                    if j
                },
            }
        report[kind][str(n)] = result
    return report


if __name__ == "__main__":
    result = run()
    save("transfer.json", result)
    for kind in result:
        for s in result[kind]:
            print(
                kind,
                s,
                {k: round(v, 2) for k, v in result[kind][s]["fit"]["means"].items()},
            )
