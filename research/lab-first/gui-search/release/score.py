"""Compare model recommendations with human outcomes reported by the study owners."""

import json
import re
from collections import defaultdict
from pathlib import Path

# Canada values read visually from the published bar chart. Its axis reads
# 'Success' without units. Only ordinal comparisons are supported here.
CANADA = [7, 9, 10, 14, 3, 21, 19]
# WRAL times are geometric means for successful clicks. Grocery times are medians.
OBSERVED = {
    ("ca", "accuracy"): dict(enumerate(CANADA, start=1)),
    ("wr", "accuracy"): dict(enumerate([86, 73, 86, 85], start=1)),
    ("wr", "time"): dict(enumerate([3.8, 7.8, 4.2, 4.9], start=1)),
    ("design", "time"): dict(enumerate([4.0, 4.2, 4.2, 5.2, 4.0, 3.6, 4.6])),
}


def score(pairs, outcome, metric):
    scores = {i: 0.0 for i in outcome}
    sign = 1 if metric == "accuracy" else -1
    total = matched = both = 0
    for r in pairs:
        a, b = r["a"], r["b"]
        score = r["margin_preferring_a"]
        scores[a] += score
        scores[b] -= score
        f = r["forward"]["logp"]
        rev = r["reverse"]["logp"]
        both += int((f[0] - f[1]) * (rev[0] - rev[1]) < 0)
        if outcome[a] != outcome[b]:
            total += 1
            matched += int(sign * (outcome[a] - outcome[b]) * score > 0)
    assert len(pairs) == len(scores) * (len(scores) - 1) // 2
    ranked = sorted(scores, key=scores.get, reverse=True)
    winner = ranked[0]
    return {
        "observed": outcome,
        "qwen_rank": ranked,
        "qwen_best_outcome": outcome[winner],
        "pairwise": [matched, total],
        "pairs_consistent_in_both_orders": [both, len(pairs)],
    }


def main():
    groups = defaultdict(list)
    for r in map(json.loads, Path("q9_pairs.jsonl").read_text().splitlines()):
        groups[r["study"], r["metric"]].append(r)
    assert groups.keys() == OBSERVED.keys()
    results = {
        f"{k[0]}_{k[1]}": score(groups[k], outcomes, k[1])
        for k, outcomes in OBSERVED.items()
    }
    ca_model = json.loads(Path("canada-prior.json").read_text())[
        "probability_by_design_1_to_7"
    ]
    matches = sum(
        (a - b) * (CANADA[i] - CANADA[j]) > 0
        for i, a in enumerate(ca_model)
        for j, b in enumerate(ca_model)
        if j > i
    )
    results["ca_codex"] = {
        "pairwise": [matches, 21],
        "rank": sorted(range(1, 8), key=lambda i: -ca_model[i - 1]),
    }
    for metric in ["accuracy", "time"]:
        r = next(row for row in groups["wr", metric] if (row["a"], row["b"]) == (2, 4))
        results["wr_" + metric]["hidden_or_blue"] = (
            "hidden" if r["margin_preferring_a"] > 0 else "blue"
        )
    recommendations = []
    for line in Path("recommendations.jsonl").read_text().splitlines():
        row = json.loads(line)
        match = re.search(r"CHOICE\D*(\d+)\D*$", row["response"], re.IGNORECASE)
        number = int(match[1]) if match else 0
        order = row["order"]
        choice = order[number - 1] if 1 <= number <= len(order) else None
        recommendations.append(
            {"study": row["study"], "order": order, "choice": choice}
        )
    assert len(recommendations) == 8
    results["recommendations"] = recommendations
    estimates = defaultdict(dict)
    for line in Path("single.jsonl").read_text().splitlines():
        row = json.loads(line)
        response = row["response"].lower().rsplit("estimate", 1)[1]
        percentage, seconds = map(float, re.findall(r"\d+(?:\.\d+)?", response))
        estimates[row["study"]][row["design"]] = (percentage, seconds)
    for (study, metric), observed in OBSERVED.items():
        values = estimates[study]
        assert values.keys() == observed.keys()
        if metric == "accuracy":
            winner = max(values, key=lambda i: values[i][0])
        else:
            winner = min(values, key=lambda i: values[i][1])
        results[study + "_" + metric]["single_image_winner"] = winner
        results[study + "_" + metric]["single_image_winner_observed"] = observed[winner]
    results["single_estimates_percent_seconds"] = estimates
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    for k, v in results.items():
        print(k, v)


if __name__ == "__main__":
    main()
