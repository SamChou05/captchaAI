"""Run paired analyses of placements in the native cache and human-study engine."""

import json
import subprocess
from pathlib import Path

import numpy as np

import priors
import radius

HERE = Path(__file__).resolve().parent


def replay(rows, stop=False, engine="engine.cjs"):
    cmd = ["node", HERE / "replay.cjs", engine]
    if stop:
        cmd.append("stop")
    p = subprocess.run(
        cmd, input=json.dumps(rows), text=True, stdout=subprocess.PIPE, check=True
    )
    result = [json.loads(x) for x in p.stdout.splitlines()]
    assert [v["id"] for v in result] == [v["id"] for v in rows]
    return result


def first_probes(levels, states, pixels, study, radius):
    probes = []
    for uid in study:
        win = pixels[states[uid] > 0]
        actions = {f"winning_{j}": p for j, p in enumerate(win[:10].tolist())}
        x, y, _ = win[0].tolist()
        actions.update(projected=[x, y, radius], tap_default=[x, y, 1])
        same = win[win[:, 2] == radius]
        if len(same):
            actions["fixed_win"] = same[0].tolist()
        probes.append({"id": uid, "bodies": levels[uid], "actions": actions})
    return probes


def extended(state, pixels):
    # Exploratory search stages added after seeing the four remaining unsolved cases.
    wins = pixels[state > 0]
    legal = pixels[state < 0]
    opts = {f"extra_win_{i + 10}": p for i, p in enumerate(wins[10:200].tolist())}
    opts.update({f"legal_{i}": p for i, p in enumerate(legal[:500].tolist())})
    grid = [
        (x, y, r)
        for r in (40, 48, 56, 64)
        for y in range(r + 1, 256 - r, 5)
        for x in range(r + 1, 256 - r, 5)
    ]
    for i in np.random.default_rng(74).permutation(len(grid)):
        opts[f"large_{i}"] = grid[i]
    rng = np.random.default_rng(77)
    for i in range(2000):
        action = wins[i % len(wins)] + rng.normal(0, 2.5, 3)
        if action[2] > 1 and np.all(action[:2] >= 0) and np.all(action[:2] <= 256):
            opts[f"jitter_{i}"] = action.tolist()
    return opts


def witness(levels, states, pixels, records):
    found = {}
    further = []
    for row in records:
        uid = row["id"]
        for key, v in row["out"].items():
            if key.startswith("winning") and v["60"] == 1:
                found[uid] = (row["actions"][key], key)
                break
        if uid not in found:
            further.append(
                {
                    "id": uid,
                    "bodies": levels[uid],
                    "actions": extended(states[uid], pixels),
                }
            )
    cost = {}
    for row in replay(further, stop=True):
        key = next(reversed(row["out"]))
        assert row["out"][key]["60"] == 1
        uid = row["id"]
        found[uid] = (row["actions"][key], key)
        cost[uid] = {
            "additional_proposals": len(row["out"]),
            "additional_legal": sum(v["60"] >= 0 for v in row["out"].values()),
        }
    assert len(found) == 125
    with Path("witnesses.jsonl").open("w") as f:
        for uid in sorted(found):
            (x, y, r), method = found[uid]
            print(
                json.dumps({"id": uid, "x": x, "y": y, "radius": r, "source": method}),
                file=f,
            )
    return found, cost


def sensitivity(levels, found, fixed):
    probes = []
    for uid, ((x, y, r), _) in sorted(found.items()):
        actions = {
            "base": [x, y, r],
            "fixed": [x, y, fixed],
            "tap_default": [x, y, 1],
            "no_ball": None,
        }
        for i in [-4, 0, 4]:
            for j in [-4, 0, 4]:
                if i or j:
                    actions[f"offset_{i}_{j}"] = [x + i, y + j, r]
        probes.append({"id": uid, "bodies": levels[uid], "actions": actions})
    summary = {}
    for engine in ["engine.cjs", "engine130.cjs"]:
        rows = replay(probes, engine=engine)
        for fps in ["60", "20"]:
            hit = {
                name: sum(row["out"][name][fps] == 1 for row in rows)
                for name in ["base", "fixed", "tap_default", "no_ball"]
            }
            neighbors = [
                sum(
                    v[fps] == 1 for k, v in row["out"].items() if k.startswith("offset")
                )
                for row in rows
            ]
            hit["offset_hits"] = sum(neighbors)
            hit["all_eight_offsets_solve"] = neighbors.count(8)
            summary[engine + "_" + fps] = hit
    return summary


def port_analysis(levels, states, pixels, study, fixed):
    records = replay(first_probes(levels, states, pixels, study, fixed))
    out = {}
    for fps in ["60", "20"]:
        hit = {
            name: sum(row["out"].get(name, {}).get(fps) == 1 for row in records)
            for name in ["winning_0", "projected", "tap_default", "fixed_win"]
        }
        hit["up_to_ten_native_wins"] = sum(
            any(v[fps] == 1 for k, v in row["out"].items() if k.startswith("winning"))
            for row in records
        )
        out[fps] = hit
    found, cost = witness(levels, states, pixels, records)
    out["additional_search"] = cost
    out["witness_replay"] = sensitivity(levels, found, fixed)
    return out


def auc(attempts):
    weights = np.diff(np.log(np.arange(1, 12)))
    solved = np.maximum.accumulate(attempts, axis=1)
    return {
        "first_count": int(solved[:, 0].sum()),
        "ten_count": int(solved[:, -1].sum()),
        "auccess10": float((solved @ weights).mean() / weights.sum()),
    }


def ranked(probes):
    records = replay(probes)
    out = {
        "coverage_template_radius": sum(r["has_win_template_radius"] for r in probes)
    }
    for name in probes[0]["native"]:
        result = {"native": auc([r["native"][name] for r in probes])}
        for fps in ["60", "20"]:
            attempts = [
                [r["out"][f"{name}_{i}"][fps] == 1 for i in range(10)] for r in records
            ]
            result[fps] = auc(attempts)
        out[name] = result
    return out


def main():
    levels, states, pixels, others, study = radius.source()
    summary = {"native": radius.evaluate(states, pixels, others, study)}
    fixed = summary["native"]["radius_coverage"]
    summary["port"] = port_analysis(levels, states, pixels, study, fixed)
    forward, reverse = priors.neighbors(levels, others, study)
    summary["transfer"] = priors.transfer(states, study, others, reverse)
    probes = priors.matched(levels, states, pixels, others, study, forward)
    summary["study_prior"] = ranked(probes)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
