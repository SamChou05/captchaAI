"""Repeat the GPT category experiment across assignment-block-balanced listener splits."""

import sys, json
import numpy as np
from study import solve_study, choose, conditions, requested, pooled, teachers
from review import historical, weights, fresh_weights, reliability
from policy import train


def split(d, rng):
    votes = d["votes"]
    blocks = [
        np.flatnonzero(((votes[(d["template"] == t) & (d["sample"] == s)] >= 0).any(0)))
        for t in (1, 2)
        for s in (1, 2, 3)
    ]
    mask = np.full(votes.shape[1], -1)
    for ix in blocks:
        goal = 9 if len(ix) == 17 else 3
        unknown = rng.permutation(ix[mask[ix] < 0])
        use = goal - (mask[ix] == 1).sum()
        assert 0 <= use <= len(unknown)
        mask[unknown] = 0
        mask[unknown[:use]] = 1
    assert mask.min() >= 0
    return mask == 1


def run(d):
    _, outputs, _ = solve_study(d, draws=8)
    t1, t2 = pooled(d)
    actual = requested(t2, d)
    obs = requested(t1, d)
    base, inner = historical(d)
    basep = requested(base, d)
    result = {}
    for name in ["sample", "degree"]:
        g = conditions(d, name)

        def utility(w):
            return float((w * actual[g]).sum(-1).mean())

        for k, score in outputs.items():
            if k in [
                "audio/single",
                "audio/ensemble",
                "audio/pooled",
                "random",
                "fixed_first",
                "fixed_extreme",
                *teachers(d),
            ]:
                result[name + "/" + k] = utility(choose(score[:, g]))
        w = weights(d, inner, g)[:, 0]
        one, each = fresh_weights(basep[g], obs[g], w[g])
        result[name + "/review1"] = utility(one)
        result[name + "/review_each"] = utility(each)
        result[name + "/prior"] = utility(choose(basep[g]))
    rel = reliability(d, base)
    for k in ["2agree_5classes", "3agree_5classes", "3agree_4classes"]:
        for name in [
            "human",
            "history_eligible",
            "emotion2vec_eligible",
            "qwen_eligible",
            "ensemble_eligible",
        ]:
            if name in rel[k]:
                result[k + "/" + name] = rel[k][name]
    g, w = train(d, "both", draws=8)
    for method in [
        "human128",
        "ensemble128",
        "ensemble_all",
        "human_all",
        "fixed_extreme",
    ]:
        result["policy/" + method] = float((w[method] * actual[g]).sum(-1).mean())
    return result


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    rng = np.random.default_rng(5001)
    rows = []
    for _ in range(16):
        d["donors"] = split(d, rng)
        rows.append(run(d))
    comparisons = []
    for task in ["sample", "degree"]:
        comparisons.extend(
            [
                [task + "/audio/single", task + "/audio/ensemble"],
                [task + "/review_each", task + "/prior"],
            ]
        )
    comparisons.append(["policy/human128", "policy/ensemble128"])
    estimates = {}
    for a, b in comparisons:
        values = [r[a] - r[b] for r in rows]
        estimates[a + " minus " + b] = dict(
            mean=np.mean(values),
            range=[min(values), max(values)],
            positive=sum(x > 0 for x in values),
        )
    print(
        json.dumps(
            dict(
                mean={k: np.mean([r[k] for r in rows]) for k in rows[0]},
                differences=estimates,
            ),
            indent=2,
        )
    )
