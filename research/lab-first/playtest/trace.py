"""Validate the logged first attempt against the complete state graph."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def parse():
    rows = sorted(map(json.loads, open("rush.jsonl")), key=lambda r: r["start_ms"])
    unique = set()
    data = defaultdict(list)
    for r in rows:
        key = (r["worker"], r["id"], r["valid"])
        if key in unique:
            continue
        unique.add(key)
        data[r["id"]].append(r)
    errors = Counter()
    total = Counter()
    result = {}
    for name, games in data.items():
        d = dict(np.load(Path("graph", name + ".npz")))
        moves = d["act"]
        offset = d["offsets"]
        dst = d["dst"]
        cfg = d["fixed"]
        keep = []
        for game in games:
            state = 0
            events = []
            valid = True
            for car, prev, next_, pick, release in game.pop("move"):
                if d["left"][state] == 0:
                    break
                if prev == next_:
                    continue
                vertical = cfg[car, 0]
                delta = (next_ - prev) // (6 if vertical else 1)
                code = 9 * car + 4 + delta
                options = moves[offset[state] : offset[state + 1]]
                j = np.flatnonzero(options == code)
                expected = d["states"][state, car]
                if len(j) != 1 or expected != (prev // 6 if vertical else prev % 6):
                    errors[game["valid"], "invalid"] += 1
                    valid = False
                    break
                i = int(j[0])
                _state = int(dst[offset[state] + i])
                events.append([state, i, _state, pick, release])
                state = _state
            goal = bool(d["left"][state] == 0)
            total[game["valid"], "games"] += 1
            if goal != game["first_win"]:
                errors[game["valid"], "goal mismatch"] += 1
            game["reachable"] = goal
            game["trajectory"] = events
            game["usable"] = valid
            keep.append(game)
        result[name] = keep
    print(total, errors)
    return result


if __name__ == "__main__":
    d = parse()
    Path("traces.json").write_text(json.dumps(d))
