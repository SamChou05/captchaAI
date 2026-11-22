"""Pick a control phrase for strong expression before synthesis, with the text held out."""

import json, sys
import numpy as np
from intensity_eval import votes, priors, measures, rates, solve_predictions
from study import fit, choose, conditions, aggregate, interval


def run(d):
    a, _ = votes(d)
    mark = measures(d, "strong")
    y, weight = rates(d, mark)
    source = (a * mark).sum(1)
    raw = {k: (p * mark).sum(1) for k, p in priors(d).items()}
    reps = 64
    out = {k: np.zeros((reps, len(source))) for k in ["single", "all", *raw]}
    rng = np.random.default_rng(541)
    K = np.full((len(y[0]), len(y[0])), 1 / 8)
    for field in ["intent", "degree", "template"]:
        K *= 1.0 + np.equal.outer(d[field], d[field])
    for s in sorted(set(d["sentence"])):
        tr = np.flatnonzero(d["sentence"] != s)
        te = np.flatnonzero(d["sentence"] == s)
        for j in range(reps):
            ix = rng.choice(tr, 128, replace=False)
            v = np.column_stack(
                [rng.random(128) < source[ix], source[ix]]
                + [x[ix] for x in raw.values()]
            )
            p = fit(K, ix, te, v)
            for k, z in zip(out, p.T):
                out[k][j, te] = z
    out["fixed_extreme"] = d["degree"][None]
    out["random"] = np.zeros((1, len(source)))
    p = conditions(d, "degree")
    u = {k: aggregate(y, weight, p, choose(a[:, p]).mean(0)) for k, a in out.items()}
    result = dict(
        policy={k: x[0] for k, x in u.items()},
        gain=interval(u["single"] - u["ensemble"]),
    )
    pred, _ = solve_predictions(d)
    gs = p[d["dense"][p].all(1)]
    inner = {}
    for name, v in pred.items():
        w = choose((v * mark).sum(-1)[:, gs]).mean(0)
        inner[name] = float((w * y[0, gs]).sum(-1).mean())
    result["high_count"] = dict(n=len(gs), rates=inner)
    return result


if __name__ == "__main__":
    print(json.dumps(run(dict(np.load(sys.argv[1]))), indent=2, allow_nan=False))
