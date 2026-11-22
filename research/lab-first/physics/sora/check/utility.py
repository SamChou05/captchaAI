"""Measure one or three new ratings after a ten-vote screen on exactly held-out votes."""

import numpy as np

from agreement import selector
from episodes import episodes
from posterior import learn, predict
from priors import POS, RATING, boot, crossfit, interval, load, write


def masks(screen, new, k, codex, qwen):
    h = screen @ POS
    a = new @ POS
    ans = {"all": np.ones(len(h), bool)}
    for j in (8, 9, 10):
        tag = str(j)
        hi = h >= j
        lo = h <= 10 - j
        eligible = lo | hi
        same = (hi & (a == k)) | (lo & (a == 0))
        bad = eligible & (codex != hi)
        ans[tag] = eligible
        ans[tag + "_pass"] = same
        ans[tag + "_codex_fails"] = bad
        if j == 8:
            ans[tag + "_low"] = lo
            ans[tag + "_high"] = hi
            ans[tag + "_low_pass"] = lo & same
            ans[tag + "_high_pass"] = hi & same
            ans[tag + "_codex_fails_pass"] = bad & same
            ans[tag + "_qwen_fails"] = eligible & (qwen != hi)
            ans[tag + "_both_fail"] = bad & (qwen != hi)
            if k == 3:
                ans[tag + "_majority_pass"] = (hi & (a >= 2)) | (lo & (a <= 1))
    return ans


def measure(d, k, fit):
    out = []
    name = selector(d)
    codex = d["z"][name] >= 4
    qwen = d["qwen_full_prob"].argmax(1) >= 3
    external, global_, details = fit
    for i, (counts, f) in enumerate(zip(d["counts"], d["folds"])):
        n = int(np.sum(counts))
        a, b, r, w = episodes(counts, k)
        tests = masks(a, b, k, codex[i], qwen[i])
        samples = np.column_stack(list(tests.values())).T * w
        forecasts = predict(external[i], global_[i], details[f], a, b, k)
        p = r @ POS
        true = r @ RATING
        variance = r @ (RATING**2) - true**2
        # Test n-13 records in both arms. For k=1 there are two additional
        # unused items sampled from the remainders. Integrate this draw.
        factor = (3 - k) / ((n - 13) * (n - 10 - k - 1))
        metrics = {
            "weight": np.ones(len(w)),
            "target_mean": true,
            "target_share": p,
            "response_mean": (b @ RATING) / k,
            "screen_mean": (a @ RATING) / 10,
        }
        for key, v in forecasts.items():
            prob = v @ POS
            val = v @ RATING
            metrics[key + "/brier"] = (prob - p) ** 2 + p * (1 - p)
            metrics[key + "/individual_mse"] = (val - true) ** 2 + variance
            metrics[key + "/group_mse"] = (val - true) ** 2 + variance * factor
            metrics[key + "/vote_accuracy"] = np.where(prob > 0.5, p, 1 - p)
            metrics[key + "/five_brier"] = 1 + np.sum(v * v - 2 * v * r, axis=1)
        vector = np.column_stack(list(metrics.values()))
        out.append(samples @ vector)
    return list(tests), list(metrics), np.stack(out)


def summary(draw, w):
    masks, columns, total = draw
    estimates = {}
    for j, key in enumerate(masks):
        v = w @ total[:, j, :]
        samples = v[:, 0].copy()
        v = v / samples[:, None]
        scores = dict(zip(columns, v.T))
        schedule = [
            ("auto10", "auto"),
            ("numeric", "auto10"),
            ("binary", "auto10"),
            ("numeric", "binary"),
            ("global_new", "global10"),
            ("sample_new", "sample10"),
        ]
        table = {}
        gains = {}
        for k in columns:
            if k.endswith("/group_mse"):
                scores[k] = np.sqrt(scores[k])
            table[k.replace("group_mse", "group_rmse")] = float(scores[k][0])
        for a, b in schedule:
            sub = {}
            for metric in (
                "brier",
                "individual_mse",
                "group_mse",
                "vote_accuracy",
                "five_brier",
            ):
                delta = scores[b + "/" + metric] - scores[a + "/" + metric]
                if metric == "vote_accuracy":
                    delta = -delta
                sub[metric.replace("group_mse", "group_rmse")] = interval(delta)
            gains[a + " vs " + b] = sub
        estimates[key] = dict(
            expected_clips=float(samples[0]), table=table, gains=gains
        )
    return estimates


def main():
    d = load()
    prior = crossfit(d)
    trained = learn(d, prior)
    draws = {}
    result = {}
    for k in (1, 3):
        draw = measure(d, k, trained)
        names, metrics, total = draw
        draws[f"masks{k}"] = names
        draws[f"cols{k}"] = metrics
        draws[f"values{k}"] = total
        result[k] = summary(draw, boot(d))
        print(k, result[k]["8"]["gains"]["numeric vs auto10"], flush=True)
    write("utility.json", result)
    np.savez_compressed("expectations.npz", **draws)


if __name__ == "__main__":
    main()
