"""Post-primary comparison restricted to complete videos lasting at most two seconds."""

import json
import numpy as np
from transfer import index, pairs, learned, interval, stats


def evaluate(d):
    vp = index(d, "vp", "train")
    allvf = index(d, "vf", "test")
    sec = d["duration"][allvf]
    short = allvf[sec <= 2]
    longer = allvf[sec > 2]
    p = pairs(d, index(d, "vp", "test"))
    out = {}
    n = len(short)
    rng = np.random.default_rng(445)
    for name, subset in [("short", short), ("long", longer), ("mixed", allvf)]:
        outputs = {}
        draws = 1 if n == len(subset) else 20
        for _ in range(draws):
            sample = rng.choice(subset, n, replace=False)
            fits = learned(d, sample, vp)
            for feat, methods in fits.items():
                result = outputs.setdefault(feat, {})
                for method, pred in methods.items():
                    if method in ["pc", "binary", "all_teachers", "original", "vq"]:
                        score = stats(d["pc"], pred, p)[1]
                        result.setdefault(method, []).append(score)
        res = dict(
            budget=n,
            pool=len(subset),
            mean_duration=float(d["duration"][subset].mean()),
            gen=len(np.unique(d["generator"][subset])),
        )
        for k, v in outputs.items():
            means = {m: np.mean(values, axis=0) for m, values in v.items()}
            res[k] = dict(
                selected={m: float(values.mean()) for m, values in means.items()},
                pc_minus={
                    m: interval(means["pc"] - values)
                    for m, values in means.items()
                    if m != "pc"
                },
            )
        out[name] = res
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(dict(np.load("study.npz"))), indent=2))
