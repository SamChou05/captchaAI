"""Cross-fit selection policies on every ordered pair of distinct ballots."""

import itertools
import json
from pathlib import Path

import numpy as np

from sensitivity import check


def ridge(x, y, w, query):
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ (x * w[:, None]) + penalty, x.T @ (w * y))
    return (query @ coef).clip(0, 1)


def main():
    data = [json.loads(line) for line in Path("pairs.jsonl").read_text().splitlines()]
    n = len(data)
    request = np.array([p["request"] for p in data])
    family = np.array([p["family"] for p in data])
    model = np.array([p["model_pct_human"] for p in data]) / 100
    rows = []
    for k, p in enumerate(data):
        vals = p["votes"]
        for a, b in itertools.permutations(range(len(vals)), 2):
            rows.append((k, vals[a], vals[b], 1 / (len(vals) * (len(vals) - 1))))
    idx, review, target, weight = np.array(rows).T
    idx = idx.astype(int)

    def per_item(x):
        return np.bincount(idx, weights=weight * x, minlength=n)

    assert np.allclose(per_item(np.ones(len(idx))), 1)
    req = request[idx]
    gen = family[idx]
    columns = [np.ones(n)]
    for key in ["family", "type", "creativity"]:
        values = np.array([p[key] for p in data])
        columns.extend([values == v for v in sorted(set(values))])
    meta = np.array(columns).T[idx]
    visual = np.column_stack([meta, model[idx]])
    predictors = {
        "metadata": meta,
        "automatic": visual,
        "one_vote": np.column_stack([visual, review]),
    }
    # Fixed, simpler calibrator checks that a noisy prior does not manufacture apparent value.
    minimal = np.column_stack([np.ones(len(idx)), model[idx]])
    predictors.update(
        visual_calibrated=minimal,
        visual_calibrated_vote=np.column_stack([minimal, review]),
    )

    def fit(hold_family):
        preds = {
            "always_human": np.ones(len(idx)),
            "copy_one_vote": review,
            "raw_visual": model[idx],
        }
        for method, x in predictors.items():
            out = np.full(len(idx), np.nan)
            for k in range(n):
                train = req != request[k]
                if hold_family:
                    train &= gen != family[k]
                test = idx == k
                out[test] = ridge(x[train], target[train], weight[train], x[test])
            assert np.isfinite(out).all()
            preds[method] = out
        return preds

    reqs = np.unique(request)
    draws = np.random.default_rng(16181).integers(len(reqs), size=(20000, len(reqs)))

    def interval(delta, mask):
        sums = np.array([delta[(request == k) & mask].sum() for k in reqs])
        counts = np.array([((request == k) & mask).sum() for k in reqs])
        denom = counts[draws].sum(axis=1)
        numeric = sums[draws].sum(axis=1)[denom > 0] / denom[denom > 0]
        return {
            "mean": float(delta[mask].mean()),
            "ci95": np.percentile(numeric, [2.5, 97.5]).tolist(),
        }

    summary = {
        "comparisons": n,
        "requests": len(reqs),
        "ballots": sum(len(p["votes"]) for p in data),
        "ordered_pairs": len(idx),
        "exact_three_way_repeat_agreement": float(per_item(review == target).mean()),
    }
    for hold_family, split in [
        (False, "held_request"),
        (True, "held_request_and_family"),
    ]:
        predictions = fit(hold_family)
        # At probability .5 choose human as a fixed, provenance-aware fallback.
        auto = predictions["automatic"]
        extra = predictions["one_vote"]
        budget = n // 4
        uncertainty = np.abs(per_item(auto) - 0.5)
        choose = np.argsort(uncertainty, kind="stable")[:budget]
        predictions["review_quarter"] = np.where(np.isin(idx, choose), extra, auto)
        score = {
            name: per_item(np.where(p >= 0.5, target, 1 - target))
            for name, p in predictions.items()
        }
        brier = {
            name: per_item(target * (1 - p) ** 2 + (1 - target) * p**2)
            for name, p in predictions.items()
        }
        for metric in [score, brier]:
            metric["review_random"] = metric["automatic"] + budget / n * (
                metric["one_vote"] - metric["automatic"]
            )
        results = {}
        for name, mask in [("all", np.ones(n, bool)), ("GPT", family == "GPT")]:
            results[name] = {
                "comparisons": int(mask.sum()),
                "requests": len(set(request[mask])),
                "approval": {k: float(v[mask].mean()) for k, v in score.items()},
                "brier": {k: float(v[mask].mean()) for k, v in brier.items()},
            }
        all_items = np.ones(n, bool)
        diff = {}
        for treatment, control in [
            ("one_vote", "automatic"),
            ("one_vote", "raw_visual"),
            ("one_vote", "visual_calibrated"),
            ("one_vote", "always_human"),
            ("visual_calibrated_vote", "visual_calibrated"),
            ("review_quarter", "automatic"),
            ("review_quarter", "review_random"),
        ]:
            diff[treatment + "_minus_" + control] = {
                k: interval(metric[treatment] - metric[control], all_items)
                for k, metric in [("approval", score), ("brier", brier)]
            }
        delta = np.where(extra >= 0.5, target, 1 - target) - np.where(
            auto >= 0.5, target, 1 - target
        )
        results.update(
            paired_differences=diff,
            budget=budget,
            expected_flips=float(per_item((auto >= 0.5) != (extra >= 0.5)).sum()),
            expected_wins=float(per_item(delta > 0).sum()),
            expected_losses=float(per_item(delta < 0).sum()),
        )
        summary[split] = results
    refit = check(
        request, np.column_stack([*columns, model]), [r["votes"] for r in data]
    )
    expected = summary["held_request"]["paired_differences"]["one_vote_minus_automatic"]
    assert np.isclose(refit["selection_gain"]["estimate"], expected["approval"]["mean"])
    assert np.isclose(refit["brier_delta"]["estimate"], expected["brier"]["mean"])
    summary["exploratory_refit_and_queue"] = refit
    Path("results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
