"""Compare individual votes and model choices on identical clips."""

import numpy as np

from data import LABELS, votes


def ci(a):
    v = np.asarray(a)
    if not len(v):
        return None
    ids = np.random.default_rng(211).integers(len(v), size=(5000, len(v)))
    return np.round(
        [v.mean(), *np.quantile(v[ids].mean(axis=1), [0.025, 0.975])], 4
    ).tolist()


def dist(y):
    return np.bincount(y, minlength=3) / len(y)


def win(f, r):
    return float((f[r] == f.max()) / sum(f == f.max()))


def analyze(rows, v, pred):
    guesses = {k: v[k] for k in ["planner", "gnn", "lstm", "codex", "simulator"]}
    for k in ["clip", "prefix"]:
        guesses["qwen_" + k] = v["q_" + k].argmax(axis=1)
    for k in [
        "trajectory_sim_all",
        "video_sim_all",
        "visual_motion_sim_all",
        "last_sim_all",
        "prefix_sim_all",
        "trajectory_panel_all",
        "video_panel_all",
        "operator_panel_all",
        "qwen_binary",
    ]:
        if k in pred:
            guesses[k] = (pred[k][0] < 0.5).astype(int)
    metrics = []
    first = []
    first_all = []
    for i, row in enumerate(rows):
        ratings = votes(row)
        counts = dist(ratings)
        sim = v["simulator"][i]
        entry = {}
        matched = {k: [] for k in ["human", *guesses]}
        for j, y in enumerate(ratings):
            ref = dist(np.delete(ratings, j))
            matched["human"].append(win(ref, y))
            for name, p in guesses.items():
                matched[name].append(win(ref, p[i]))
        entry["heldout"] = {k: float(np.mean(ls)) for k, ls in matched.items()}
        entry["vs_sim"] = {
            "human": counts[sim],
            **{k: float(p[i] == sim) for k, p in guesses.items()},
        }
        entry["vs_sim_binary"] = {
            "human": counts[0] if sim == 0 else 1 - counts[0],
            **{k: float((p[i] == 0) == (sim == 0)) for k, p in guesses.items()},
        }
        entry["vs_person"] = {
            "human": float(
                np.mean([dist(np.delete(ratings, j))[y] for j, y in enumerate(ratings)])
            ),
            **{k: counts[p[i]] for k, p in guesses.items()},
        }
        entry["disputed"] = bool(v["codex"][i] != v["planner"][i])
        entry["consensus"] = float(counts.max())
        entry["duration"] = row["duration"]
        for rec in row["responses"]:
            if rec["index"] != 0:
                continue
            y = LABELS.index(rec["answer"])
            f = dist(votes(row, exclude={rec["participant"]}))
            a = {
                "human": float(y == sim),
                "human_vs_panel": win(f, y),
                **{k: float(p[i] == sim) for k, p in guesses.items()},
            }
            first_all.append(a)
            if rec["qualified"]:
                first.append(a)
        metrics.append(entry)
    out = {}
    for group in ["all", "disputed", "high_consensus", "short"]:
        values = [
            r
            for r in metrics
            if group == "all"
            or (group == "disputed" and r["disputed"])
            or (group == "high_consensus" and r["consensus"] >= 0.8)
            or (group == "short" and r["duration"] <= 5)
        ]
        if not values:
            continue
        source = {"n": len(values)}
        for task in ["heldout", "vs_sim", "vs_sim_binary", "vs_person"]:
            source[task] = {
                k: round(np.mean([r[task][k] for r in values]), 4)
                for k in values[0][task]
            }
            source[task + "_gain"] = {
                k: ci([r[task]["human"] - r[task][k] for r in values])
                for k in [
                    "planner",
                    "gnn",
                    "codex",
                    "trajectory_sim_all",
                    "visual_motion_sim_all",
                ]
            }
        out[group] = source
    for key, groups in [("first", first), ("first_complete", first_all)]:
        out[key] = {
            "n": len(groups),
            "correct": {k: sum(r[k] for r in groups) for k in groups[0]},
        }
    intervals = [
        rec["seconds"]
        for r in rows
        for rec in r["responses"]
        if rec["qualified"] and rec["seconds"] is not None
    ]
    out["seconds"] = {
        "clip_q": np.percentile(
            [r["duration"] for r in rows], [0, 25, 50, 75, 100]
        ).tolist(),
        "interval_q": np.percentile(intervals, [0, 25, 50, 75, 100]).tolist(),
        "n_intervals": len(intervals),
        "over_1h": sum(x > 3600 for x in intervals),
        "median_under_1h": float(np.median([x for x in intervals if x < 3600])),
    }
    return out
