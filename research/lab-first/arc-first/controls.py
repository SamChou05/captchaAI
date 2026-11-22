"""How much can simpler opening-board covariates explain the first-move effect?"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forecast import DRAWS, contrast, design, inputs, losses, opener, predict, read


def legal(move, allowed):
    if not move or move[0] not in allowed:
        return False
    return (
        len(move) == 1
        if move[0] != 6
        else len(move) == 3 and all(0 <= t < 64 for t in move[1:])
    )


def features(games, meta, readers, traces):
    board, full, one, three, forecasts = [], [], [], [], []
    rng = np.random.default_rng(335)
    for g in games:
        key = next(k for k, v in meta.items() if v["game"] == g)
        info = meta[key]
        allowed = info["actions"]
        board.append(
            [
                6 in allowed,
                any(k in allowed for k in (1, 2, 3, 4)),
                5 in allowed,
                7 in allowed,
                info["ncolors"],
                info["occupied"],
                info["edges"],
            ]
        )
        options = []
        pred = []
        for reader in readers:
            t = reader[key]
            assert (
                len(t["moves"]) == 3 and t["median"] >= 1 and 0 <= t["by16pct"] <= 100
            )
            pred.append([np.log1p(t["median"]), t["by16pct"] / 100])
            for move in t["moves"]:
                assert legal(move, allowed), (key, move)
                options.append({"actions": [move]})
        models = [r for r in traces if r["game"] == g and not r["human"]]
        forecasts.append(np.mean(pred, axis=0))
        full.append(opener(options, models))
        for _ in range(DRAWS):
            sample = [options[k] for k in rng.choice(len(options), 3, replace=False)]
            one.append(opener(sample[:1], models))
            three.append(opener(sample, models))

    def expand(x):
        return np.repeat(np.asarray(x), DRAWS, axis=0)

    return (
        expand(board),
        expand(full),
        {1: np.array(one), 3: np.array(three)},
        expand(forecasts),
    )


def compare(runs, traces, meta, readers, cohort):
    games, xx, y = design(runs, traces, cohort, False)
    fold = np.repeat(np.arange(len(games)), DRAWS)
    board, full, sampled, direct = features(games, meta, readers, traces)
    auto = xx["auto"]
    known = np.column_stack((auto, board))
    arms = {
        "auto": auto,
        "duplicate_agent": np.column_stack((auto, auto[:, -4:])),
        "board_only": board,
        "known": known,
    }
    contrasts = [("known", "auto"), ("board_only", "auto"), ("duplicate_agent", "auto")]
    composite = np.column_stack((known, full, direct))
    arms["composite"] = composite
    contrasts.extend([("composite", "auto"), ("composite", "known")])
    for n in (1, 3):
        tap = xx[f"human{n}_one"][:, -4:]
        for name, base in [("auto", auto), ("known", known)]:
            typ = f"{name}_type{n}"
            real = f"{name}_human{n}"
            arms[typ] = np.column_stack((base, tap[:, :2]))
            arms[real] = np.column_stack((base, tap))
            contrasts.extend([(typ, name), (real, name), (real, typ)])
        contrasts.append((f"auto_human{n}", "duplicate_agent"))
        model = f"known_forecast{n}"
        joint = f"composite_human{n}"
        arms[model] = np.column_stack((known, sampled[n]))
        arms[joint] = np.column_stack((composite, tap))
        contrasts.extend(
            [(f"known_human{n}", model), (joint, "composite"), (joint, "known")]
        )
    errs = {k: losses(predict(v, y, fold), y) for k, v in arms.items()}
    errs["raw_readers"] = losses(direct, y)
    draws = np.random.default_rng(4516).integers(len(games), size=(5000, len(games)))
    changes = {
        a + " minus " + b: contrast(errs[a] - errs[b], draws) for a, b in contrasts
    }
    return {
        "mae": {k: v.mean(axis=0).tolist() for k, v in errs.items()},
        "change": changes,
        "game_mae_actions": {
            k: dict(zip(games, v[:, 1].tolist())) for k, v in errs.items()
        },
    }


def grade(runs, traces, meta):
    allowed = {b["game"]: b["actions"] for b in meta.values()}
    groups = {"original": runs, "selected_human": [], "agents": []}
    for r in traces:
        if r["game"] in allowed:
            groups["selected_human" if r["human"] else "agents"].append(r)
    result = {}
    for name, rows in groups.items():
        ok = sum(
            bool(inputs(r)) and legal(inputs(r)[0], allowed[r["game"]]) for r in rows
        )
        result[name] = {"pass": ok, "n": len(rows)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    meta = json.loads((HERE / "board_info.json").read_text())
    readers = [json.loads((HERE / f"reader{i}.json").read_text()) for i in (1, 2)]
    assert all(set(r) == set(meta) for r in readers)
    traces = read(HERE / "prefixes.jsonl.gz")
    runs = [json.loads(line) for line in args.original.read_text().splitlines()]
    assert {r["game"] for r in runs} == {v["game"] for v in meta.values()}
    result = {
        "metrics": [
            "log1p_upper_median_actions",
            "upper_median_actions",
            "fraction_solved_by_16",
        ],
        "legal_first_action": grade(runs, traces, meta),
    }
    for cohort in ("original", "think_aloud"):
        result[cohort] = compare(runs, traces, meta, readers, cohort)
    print(json.dumps(result, indent=2, allow_nan=False))
