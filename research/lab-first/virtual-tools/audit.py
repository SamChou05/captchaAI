"""Audit people, alternate-tool replays, and archived specialist performance."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import replay
from policy import VARIANTS, records


def population(rows):
    time = np.array([v["ms"] for v in rows]) / 1000
    passes = np.array([v["pass1"] for v in rows], bool)
    counts = defaultdict(list)
    for v in rows:
        counts[v["room"]].append(v["pass1"])
    return {
        "n": len(rows),
        "passes": int(passes.sum()),
        "mean_level_pass": np.mean([np.mean(v) for v in counts.values()]),
        "end_success": sum(v["end"] for v in rows),
        "win_120": sum(v["first_win120"] > 0 for v in rows),
        "any_win": sum(v["first_win"] > 0 for v in rows),
        "wins_after_retry": sum(v["first_win120"] > 1 for v in rows),
        "no_retry_failed": sum(v["tries"] == 1 and not v["end"] for v in rows),
        "median_s": float(np.median(time)),
        "p10_p90": np.quantile(time, [0.1, 0.9]).tolist(),
        "pass_median_s": float(np.median(time[passes])) if passes.any() else None,
        "at24": int((time <= 2.4).sum()),
        "wins24": int((passes & (time <= 2.4)).sum()),
        "at5": int((time <= 5).sum()),
        "wins5": int((passes & (time <= 5)).sum()),
        "mean_attempts": np.mean([v["tries"] for v in rows]),
    }


def histories(rows):
    stage = {}
    for name in ["Original", "Validation"]:
        first = [v for v in rows if v["stage"] == name and v["room"] != "FridgeMagnet"]
        replayed = [v for v in first if v["room"] not in replay.MISSING]
        early = [v for v in first if v["order"] == 2]
        stage[name] = {
            "all": population(first),
            "replayed": population(replayed),
            "first_after_practice": population(early),
        }
    return stage


def by_room(rows):
    groups = defaultdict(list)
    for v in rows:
        groups[v["room"]].append(v)
    result = {}
    for room, items in groups.items():
        section = {
            k: [v for v in items if v["source"] == k]
            for k in ["human", "prior", "ssup"]
        }
        human = section["human"]
        samples = np.array([v["swaps"] for v in human])
        observed = np.array([v["tool"] for v in human]) - 1
        metrics = {}
        for name, runs in section.items():
            rate = []
            tool_counts = []
            for k in [1, 2, 3]:
                ok = [v["outcome"] == 1 for v in runs if v["tool"] == k]
                rate.append(float(np.mean(ok)) if ok else 0.0)
                tool_counts.append(len(ok))
            metrics[name] = {
                "by_tool_pass": rate,
                "tool_counts": tool_counts,
                "conditional_tool": np.mean(rate),
                "recorded": np.mean([v["pass1"] for v in runs]),
                "realized": np.mean([v["outcome"] == 1 for v in runs]),
                "discrepancies": sum(v["outcome"] != v["pass1"] for v in runs),
            }
        chosen = int(np.argmax(metrics["prior"]["by_tool_pass"]))
        eligible = observed == chosen
        wins = samples[:, chosen] == 1
        lower = (wins & eligible).mean()
        policy = {
            "fixed": chosen + 1,
            "uniform_replay": float(np.mean(samples == 1)),
            "uniform_legal": float(np.mean(samples != -1)),
            "auto_replay": float(wins.mean()),
            "auto_legal": float(np.mean(samples[:, chosen] != -1)),
            "matched": int(eligible.sum()),
            "matched_pass": int((wins & eligible).sum()),
            "bounds": [lower, lower + 1 - eligible.mean()],
            "other_n": int((~eligible).sum()),
            "other_pass": int((wins & ~eligible).sum()),
        }
        result[room] = {
            "stage": human[0]["stage"],
            "history": population(human),
            "models": metrics,
            "policy": policy,
        }
    return result


def aggregate(data):
    out = {}
    for key in ["Original", "Validation", "variants", "novel"]:
        stage = "Original" if key == "Original" else "Validation"
        rows = [
            v
            for k, v in data.items()
            if v["stage"] == stage
            and (
                key in ("Original", "Validation")
                or (k in VARIANTS) == (key == "variants")
            )
        ]
        src = {}
        for method in ["human", "prior", "ssup"]:
            t = [r["models"][method] for r in rows]
            src[method] = {
                k: np.mean([x[k] for x in t])
                for k in ["realized", "recorded", "conditional_tool"]
            }
            src[method]["discrepancies"] = sum(x["discrepancies"] for x in t)
        vals = [r["policy"] for r in rows]
        report = {
            k: np.mean([x[k] for x in vals], axis=0).tolist()
            for k in [
                "auto_replay",
                "auto_legal",
                "uniform_replay",
                "uniform_legal",
                "bounds",
            ]
        }
        for k in ["matched", "matched_pass", "other_n", "other_pass"]:
            report[k] = sum(x[k] for x in vals)
        out[key] = {"models": src, "policy": report}
    return out


def auccess(rows):
    grouped = defaultdict(list)
    for v in rows:
        if v["room"] == "FridgeMagnet":
            continue
        n = v["tries"]
        if not v["end"]:
            n = 11
        if v["source"] == "human":
            n = v["first_win120"] or 11
        value = max(0.0, np.log(11 / n)) / np.log(11)
        grouped[v["room"]].append(value)
    return np.mean([np.mean(v) for v in grouped.values()])


def setup():
    rooms = {}
    for stage in ["Original", "Validation"]:
        info = defaultdict(dict)
        for v in replay.humans(stage):
            if v["room"] not in replay.MISSING:
                info[v["room"]]["instruction"] = replay.scene(stage, v["room"])[
                    "sucText"
                ]
        folder = (replay.ROOT / "data" / replay.LOGS[stage]).parents[1] / "models"
        with (folder / "guessing_stats.csv").open() as f:
            for name, t, p in csv.reader(f):
                name = "Unsupport" if name == "UnSupport" else name
                if name in info:
                    info[name].setdefault("guessing", [None] * 3)[int(t[-1]) - 1] = (
                        float(p)
                    )
        d = defaultdict(list)
        for _, v in replay.read(folder / "altmod_dqn.csv"):
            if float(v["AttemptNum"]) == 0:
                d[v["Trial"]].append(v["TotalAttempts"] == "1")
        for name in info:
            info[name]["dqn"] = np.mean(d[name])
            info[name]["stage"] = stage
        rooms.update(info)
    Path("controls.json").write_text(json.dumps(rooms, indent=2, allow_nan=False))
    source = defaultdict(dict)
    for version in ("Original", "Validation"):
        h = list(replay.humans(version))
        seen = {v["room"] for v in h}
        s = [v for v in replay.auto(version, "ssup") if v["room"] in seen]
        source[version] = {"human": auccess(h), "ssup": auccess(s)}
    return source


if __name__ == "__main__":
    timing = histories(records(all_human=True))
    rooms = by_room(records())
    source = setup()
    data = {
        "timing": timing,
        "summary": aggregate(rooms),
        "auc": source,
        "rooms": rooms,
    }
    Path("audit.json").write_text(json.dumps(data, indent=2, allow_nan=False))
