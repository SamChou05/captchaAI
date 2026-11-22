"""Training and perception of intended cooperation on held-out PHASE environments."""

import json
from pathlib import Path

import numpy as np

import data
import people


def win(p, target):
    i, j = np.triu_indices(target.shape[-1], k=1)
    ranks = np.sign(p[:, i] - p[:, j])
    return (target[..., i] + target[..., j]) / 2 + ranks * (
        target[..., i] - target[..., j]
    ) / 2


def pair_ci(values, n):
    i, j = np.triu_indices(n, k=1)
    weights = np.random.default_rng(123851).multinomial(n, [1 / n] * n, size=4000)
    count = weights[:, i] * weights[:, j]

    def run(v):
        means = (count @ v) / count.sum(axis=1).clip(1)
        return np.round([v.mean(), *np.quantile(means, [0.025, 0.975])], 4).tolist()

    return {k: run(v) for k, v in values.items()}


def train(rows, v, scores):
    target = np.array([np.mean(data.votes(r) == 0) for r in rows])
    f = v["simulator"] == 0
    hard = v["planner"] != v["codex"]
    groups = {}
    for typ, mask in [("all", np.ones(len(f), bool)), ("disputed", hard)]:
        pred = {}
        loss = {}
        selected = {}
        elig = f & mask
        for name, p in scores.items():
            e = (p - target) ** 2 + target * (1 - target)
            loss[name] = e.mean(0)[mask]
            selected[name] = win(p[:, elig], target[elig]).mean(0)
            pred[name] = {
                "brier": round(loss[name].mean(), 4),
                "rated_friendly": round(selected[name].mean(), 4),
                "mean_accuracy": round(
                    np.where(p >= 0.5, target, 1 - target)[:, mask].mean(), 4
                ),
            }
        diff = []
        for feature in ["video", "trajectory", "visual_motion", "operator"]:
            a = feature + "_single_32"
            diff.extend(
                (a, b)
                for b in [
                    feature + "_sim_32",
                    feature + "_sim_all",
                    feature + "_planner_32",
                    "intent_single_32",
                    "trajectory_sim_all",
                ]
            )
            diff.append((feature + "_panel_all", feature + "_sim_all"))
        diff.extend(
            [
                ("operator_panel_all", "intent_panel_all"),
                ("operator_panel_all", "visual_motion_sim_all"),
            ]
        )
        bc = {a + "_minus_" + b: people.ci(loss[b] - loss[a]) for a, b in diff}
        rc = pair_ci(
            {a + "_minus_" + b: selected[a] - selected[b] for a, b in diff}, sum(elig)
        )
        groups[typ] = {
            "n": int(mask.sum()),
            "intent_friendly": int(elig.sum()),
            "metrics": pred,
            "brier_reduction": bc,
            "rerank_gain": rc,
        }
    return groups


def confirm(rows, v, scores):
    # Disjoint people supply new ratings and judge the legibility of selected clips.
    case = np.flatnonzero(v["simulator"] == 0)
    votes = [
        {
            x["participant"]: float(x["answer"] == "friendly")
            for x in rows[i]["responses"]
            if x["qualified"]
        }
        for i in case
    ]
    ids = sorted(set().union(*(set(x) for x in votes)))
    rng = np.random.default_rng(2089)
    probes = []
    targets = []
    while len(probes) < 300:
        chosen = set(rng.choice(ids, len(ids) // 2, replace=False))
        donor = [[v for i, v in row.items() if i in chosen] for row in votes]
        other = [[v for i, v in row.items() if i not in chosen] for row in votes]
        if not all(donor) or not all(other):
            continue
        probes.append([rng.choice(v) for v in donor])
        targets.append([np.mean(y) for y in other])
    labels = np.array(probes)
    target = np.array(targets)
    methods = {"human": labels, "uniform": np.zeros_like(labels), "oracle": target}
    for k in [
        "trajectory_sim_all",
        "visual_motion_sim_all",
        "video_sim_all",
        "visual_motion_panel_all",
        "operator_panel_all",
    ]:
        base = scores[k][:, case]
        methods[k] = base
        methods[k + "_plus_vote"] = 0.8 * base + 0.2 * labels
        methods[k + "_plus_planner"] = 0.8 * base + 0.2 * scores["planner"][:, case]
        methods[k + "_plus_codex"] = 0.8 * base + 0.2 * scores["codex"][:, case]
    output = {}
    for typ in ["all", "disputed"]:
        keep = (
            np.ones(len(case), bool)
            if typ == "all"
            else (v["planner"] != v["codex"])[case]
        )
        value = {
            k: win(p[:, keep], target[:, keep]).mean(0) for k, p in methods.items()
        }
        metrics = {k: round(x.mean(), 4) for k, x in value.items()}
        diffs = {}
        for k in methods:
            if not k.endswith("_plus_vote"):
                continue
            base = k.removesuffix("_plus_vote")
            for b in [base, base + "_plus_codex", base + "_plus_planner"]:
                diffs[k + "_minus_" + b] = value[k] - value[b]
        output[typ] = {
            "n": int(keep.sum()),
            "metrics": metrics,
            "gains": pair_ci(diffs, keep.sum()),
        }
    return output


def main():
    rows, v, scores = data.fit()
    result = {
        "people": people.analyze(rows, v, scores),
        "transfer": train(rows, v, scores),
        "target_item": confirm(rows, v, scores),
    }
    Path("results.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
