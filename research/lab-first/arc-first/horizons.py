"""Matched action budgets on 25 public ARC demo games. No benchmark calls."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HORIZONS = (1, 3, 8, 16, 32, 64, None)


def compact(root):
    players = {}
    for path in sorted(root.rglob("actions.json")):
        r = json.loads(path.read_text())
        row = {k: r[k] for k in ("game", "actor", "human", "level1", "actions")}
        if r["human"]:
            players.setdefault(r["actor"], len(players))
            row["actor"] = players[r["actor"]]
            observed = json.loads(path.with_name("observed_actions.json").read_text())[
                "observed"
            ]
            row["observed"] = []
            row["times_s"] = []
            for e in observed:
                action = e["action"]
                k = action["action_id"]
                if e["kind"] == "live_action_undone":
                    # The record contains the action being undone, not the new input.
                    move = [7]
                else:
                    assert e["kind"] == "live_action_executed"
                    move = [k, action["x"], action["y"]] if k == 6 else [k]
                row["observed"].append(move)
                row["times_s"].append(round(e["time_ms"] / 1000, 2))
        yield row


def read(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def rates(rows):
    grouped = defaultdict(list)
    for r in rows:
        lev = r["level1"]
        grouped[r["game"]].append(
            [
                bool(lev["completed"] and (k is None or lev["actions"] <= k))
                for k in HORIZONS
            ]
        )
    games = sorted(grouped)
    assert len(games) == 25
    result = {k: np.sum(grouped[k], axis=0).tolist() for k in games}
    counts = [len(grouped[g]) for g in games]
    solved = np.array(list(result.values()))
    by_game = solved / np.array(counts)[:, None]
    return by_game, {
        "runs": len(rows),
        "total_solved": solved.sum(axis=0).tolist(),
        "game_weighted_solve_fraction": by_game.mean(axis=0).tolist(),
        "by_game": result,
        "runs_per_game": dict(zip(games, counts)),
    }


def contrast(delta, draws):
    return np.stack(
        [
            delta.mean(axis=0),
            *np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0),
        ],
        axis=-1,
    ).tolist()


def summarize(rows):
    human = [r for r in rows if r["human"]]
    agents = sorted({r["actor"] for r in rows if not r["human"]})
    assert len(rows) == 394 and len(human) == 144 and len(agents) == 10
    h, reference = rates(human)
    original = [
        json.loads(line)
        for name in ("original.jsonl", "legacy.jsonl")
        for line in (HERE / "baseline" / name).read_text().splitlines()
    ]
    assert len(original) == 340
    baseline, unselected = rates(original)
    assert unselected["by_game"].keys() == reference["by_game"].keys()
    draws = np.random.default_rng(12113).integers(25, size=(5000, 25))
    timing = {}
    for n in HORIZONS[:4]:
        ts = np.array([r["times_s"][n - 1] for r in human])
        timing[n] = {
            "quartiles_s": np.quantile(ts, [0.25, 0.5, 0.75]).tolist(),
            "within_3s": int((ts <= 3).sum()),
            "observed_canonical_prefix_differs": sum(
                r["observed"][:n] != r["actions"][:n] for r in human
            ),
        }
    out = {
        "budgets": HORIZONS,
        "selected_human": reference,
        "original_human": unselected,
        "participants": len({r["actor"] for r in human}),
        "elapsed_to_nth_logged_input": timing,
        "agents": {},
    }
    for actor in agents:
        a, report = rates([r for r in rows if r["actor"] == actor])
        assert report["runs"] == 25 and set(report["by_game"]) == set(
            reference["by_game"]
        )
        report["human_minus_agent_by_game_ci"] = contrast(h - a, draws)
        report["original_minus_agent_by_game_ci"] = contrast(baseline - a, draws)
        out["agents"][actor] = report
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extract", type=Path, help="optional numeric directory made by fetch.py"
    )
    parser.add_argument("--data", type=Path, default=HERE / "prefixes.jsonl.gz")
    args = parser.parse_args()
    if args.extract:
        records = list(compact(args.extract))
        assert len(records) == 394
        contents = "".join(
            json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
            for row in records
        )
        args.data.write_bytes(gzip.compress(contents.encode(), mtime=0))
    print(json.dumps(summarize(read(args.data)), indent=2, allow_nan=False))
