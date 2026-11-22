"""Fresh single votes for Sora after training on two related annotation archives."""

import json, sys
import numpy as np
from transfer import predict
from helpers import standard, moments, measure, probes, draw_boot, boot_mean

REPS = 128
RAW = ("qwen_full", "codex_full", "phyprobe", "ppe")
BUDGETS = (32, 64, 128)


def forecasts(d, h):
    assert np.array_equal(d["ids"], h["ids"])
    n = len(d["ids"])
    hint = probes(d, draws=REPS)[0][:, :, 0]
    mean, _ = moments(d)
    extra = d["ratings"]
    names = list(d["rating_names"])
    teachers = extra[:, [names.index(k) for k in RAW]]
    priors = {k: h[k] for k in h if k.startswith(("vf_", "vp_", "both_"))}
    prior = np.column_stack([priors["both_dino"], priors["both_joint"]])
    full = np.column_stack([prior, extra])
    output = {k: v[None] for k, v in priors.items()}
    for idx, k in enumerate(names):
        output[k] = extra[:, idx][None]
    output["average"] = np.zeros((1, n))
    output["average_plus_history"] = np.zeros((1, n))
    output["oracle"] = mean[None]
    output["random"] = np.zeros((1, n))
    for f in np.unique(d["folds"]):
        test = d["folds"] == f
        pool = np.flatnonzero(~test)
        a = standard(teachers, pool).mean(1)
        output["average"][0, test] = a[test]
        output["average_plus_history"][0, test] = (
            4 * a[test] + standard(prior[:, 1], pool)[test]
        ) / 5
        for rep in range(REPS):
            cand = np.random.default_rng(8875 + 4000 * f + rep).permutation(pool)
            for budget in BUDGETS:
                tr = cand[:budget]
                vals = {
                    "human": hint[rep],
                    "binary": (hint[rep] >= 4).astype(float),
                    "all_votes": mean,
                    "auto": standard(teachers, tr).mean(1),
                }
                # All pooled outcomes have the same training-source scale, matching old labels.
                y = standard(np.column_stack(list(vals.values())), tr)
                methods = {}
                for kind in ("dino", "joint"):
                    offset = h["both_" + kind][:, None]
                    K = h["posterior_" + kind]
                    methods["pool_" + kind] = offset + predict(
                        K, [tr], (y - offset)[tr]
                    )
                for name, features in [("adapter", full), ("target_only", extra)]:
                    xs = standard(features, tr)
                    xt = xs[tr]
                    coefs = np.linalg.solve(
                        xt.T @ xt + 10 * np.eye(xs.shape[1]), xt.T @ y[tr]
                    )
                    methods[name] = xs @ coefs
                for name, p in methods.items():
                    for k, v in zip(vals, p.T):
                        title = f"{budget}/{name}/{k}"
                        if title not in output:
                            output[title] = np.zeros((REPS, n))
                        output[title][rep, test] = v[test]
    return output


def evaluate(d, pred, boot):
    mean, pos = moments(d)
    y = mean[None]
    p = pos[None]
    scores = {}
    for name, v in pred.items():
        a = measure(d, v, y, p)
        a.pop("score_mse")
        scores[name] = a
    results = {
        "ppe_frames": int(d["ppe_frames"]),
        "ratings": int(d["counts"].sum()),
        "scores": scores,
    }
    if boot:
        W = draw_boot(d, boot)
        comparisons = {}
        direct = [
            "both_joint",
            "average",
            "average_plus_history",
            "vf_joint",
            "vp_joint",
            *RAW,
            "prompt_only",
            "premise",
        ]
        for method in ["pool_joint", "pool_dino", "adapter"]:
            key = f"128/{method}/human"
            comparisons[key] = (
                ["128/" + method + "/" + v for v in ("auto", "binary", "all_votes")]
                + direct
                + ["128/target_only/human"]
            )
            if method == "pool_dino":
                comparisons[key].append("both_dino")
        required = set(comparisons)
        for v in comparisons.values():
            required.update(v)
        cis = {}
        for outcome, t in [("retained_mean", y), ("retained_positive", p)]:
            z = {k: boot_mean(d, pred[k], t, W) for k in sorted(required)}
            delta = {}
            for model, controls in comparisons.items():
                delta[model] = {}
                for control in controls:
                    change = scores[model][outcome] - scores[control][outcome]
                    ci = np.quantile(z[model] - z[control], [0.025, 0.975]).tolist()
                    delta[model][control] = [change, *ci]
            cis[outcome] = delta
        results["differences"] = cis
        results["boot"] = boot
    return results


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    h = dict(np.load("history.npz"))
    pred = forecasts(d, h)
    res = evaluate(d, pred, int(sys.argv[2]))
    print(json.dumps(res, indent=2, allow_nan=False))
