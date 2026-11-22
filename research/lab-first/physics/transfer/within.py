"""Follow-up in matched VF2 pairs, removing both evaluated generator families from training."""

from collections import defaultdict
import json
import numpy as np
from transfer import (
    index,
    pairs,
    kernels,
    predict,
    sources,
    summarize,
    stats,
    interval,
    raw,
)


def study(d):
    # Raw clip comparators are available to predict a new clip.
    # PhyProbe saw one member of each pair in its training set. Remove its outputs.
    d = dict(d)
    d.pop("phyprobe", None)
    vf = index(d, "vf")
    targets = pairs(d, vf)
    scores = defaultdict(dict)
    all_prior = raw(d, vf)
    raw_scores = {k: v for k, v in all_prior.items() if np.isfinite(v[vf]).all()}
    raw_scores["tier"] = -d["tier"]
    # Choose 128 items in deterministic random order; rerankings share the exact training set.
    order = np.random.default_rng(7331).permutation(vf)
    all_targets = ["pc", "binary", "vq", "ta", "tier", "codex", "qwen", "all_teachers"]
    maker = lambda: np.full(len(d["id"]), np.nan)
    counts = []
    pred_5 = maker()
    for i, j in targets:
        f1, f2 = d["family"][[i, j]]
        valid = order[~np.isin(d["family"][order], [f1, f2])]
        ix = valid[:128]
        counts.append(len(valid))
        assert len(ix) == 128 and d["pair"][i] not in d["pair"][ix]
        expected = sources(d, ix)
        y = np.column_stack([expected[k] for k in all_targets])
        for feat, k in kernels(d, ix).items():
            p = predict(k, [ix], y)
            for col, name in enumerate(all_targets):
                if name not in scores[feat]:
                    scores[feat][name] = maker()
                scores[feat][name][[i, j]] = p[[i, j], col]
            if feat == "joint":
                tr = p[ix, 0].mean()
                pred_5[[i, j]] = (p[[i, j], 0] - tr) * d["pc"][ix].std() + d["pc"][
                    ix
                ].mean()
    ans = dict(min_eligible=min(counts), subsets={}, pass_rates={})
    a, b = targets.T
    hard = (d["codex"][a] - d["codex"][b]) * (d["qwen"][a] - d["qwen"][b]) < 0
    for name, keep in [
        ("all", np.ones(len(targets), bool)),
        ("same_tier", np.equal(*d["tier"][targets].T)),
        ("model_disagreement", hard),
    ]:
        pa = targets[keep]
        res = dict(
            pairs=len(pa),
            unequal=int((d["pc"][pa[:, 0]] != d["pc"][pa[:, 1]]).sum()),
            raw=summarize(d, pa, raw_scores, False),
        )
        for feat, p in scores.items():
            res[feat] = summarize(d, pa, p)
            hs = stats(d["pc"], p["pc"], pa)[1]
            res[feat]["pc_minus_direct"] = {
                k: interval(hs - stats(d["pc"], r, pa)[1])
                for k, r in raw_scores.items()
            }
        ans["subsets"][name] = res
    for name, pred in [
        ("constant_three", np.full(len(vf), 3)),
        ("codex", d["codex"][vf]),
        ("qwen", np.argmax(d["qwen_probs"][vf], axis=1) + 1),
        ("learned", np.rint(pred_5[vf]).clip(1, 5)),
    ]:
        target = d["pc"][vf]
        ans["pass_rates"][name] = dict(
            exact=float((pred == target).mean()),
            within_one=float((np.abs(pred - target) <= 1).mean()),
            binary=float(((pred >= 4) == (target >= 4)).mean()),
        )
    return ans


if __name__ == "__main__":
    print(json.dumps(study(dict(np.load("study.npz"))), indent=2, allow_nan=False))
