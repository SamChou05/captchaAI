"""Join released live moves, observer responses and simulation distributions by exact board."""

import ast
import csv
import gzip
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

REV = "9e52b3acf1a95f81e20d2e4644b01c219557e81e"
UP = Path("intuitive-game-reasoning-" + REV)
MODEL = Path("model-data-paper")
SIM = {
    "intuitive": "play-exp/final_data/heuristics.txt",
    "expert": "play-exp/2025-07-02_heuristic_search_eg.pickle",
    "depth3": "play-exp/final_data/depth3-new-may24.pickle",
}


def read(file):
    return json.loads((UP / file).read_text())


class Simple(pickle.Unpickler):
    def find_class(self, m, n):
        raise ValueError((m, n))


def prepare():
    tasks = read("stimuli/game2idx.json")
    raw = read("human-data/play-exp/human-v-human/final-play/final_agg.json")
    arena = sorted({a for data in raw.values() for a in data["arena"]})
    ids = {v: i for i, v in enumerate(arena)}
    group = {}
    codes = {}
    with (UP / "stimuli/parsable_stimuli_labels.csv").open() as f:
        spec = {int(r["index"]): r for r in csv.DictReader(f)}
    rules = {}
    matches = []
    errors = Counter()
    states = {}
    for key, row in raw.items():
        game = tasks[key]
        spec_row = spec[game]
        cols = [
            "N",
            "N-for-win",
            "player1-diag-win",
            "player1-hv-win",
            "player2-diag-win",
            "player2-hv-win",
            "diff-win",
            "player1-2pieces",
            "player2-2pieces",
        ]
        rule = {k: int(spec_row[k]) for k in cols}
        rule.update(name=key, label=spec_row["label"])
        rules[game] = rule
        for j, a in enumerate(row["arena"]):
            pair = ids[a]
            order = row["order2player"][j]
            for v in order.values():
                assert group.setdefault(v, pair) == pair
                codes.setdefault(v, len(codes))
            b = np.array(ast.literal_eval(row["boards"][j]), int)
            if not len(b) or len(b) == 1:
                errors["empty"] += 1
                continue
            dt = b[1:] != b[:-1]
            if not np.all(dt.sum((1, 2)) == 1):
                errors["multiple_cells"] += 1
                continue
            assert not b[0].any()
            rule["shape"] = b.shape[1:]
            outcome = row["outcome"][j]
            if outcome == "Draw":
                payoff = 0
            elif outcome == order["1"]:
                payoff = 1
            elif outcome == order["2"]:
                payoff = -1
            else:
                raise ValueError("missing outcome")
            scores = row["player_judgements"][j]
            ratings = (
                [s[0] for s in scores.values() if s and np.isfinite(s[0])]
                if row["judgement_type"][j] == "fun"
                else []
            )
            match = len(matches)
            matches.append(
                {
                    "game": game,
                    "pair": pair,
                    "payoff": payoff,
                    "fun": ratings,
                    "duration": row["duration"][j],
                    "length": len(dt),
                }
            )
            ts = row["move_times"][j]
            for turn, (r, c) in enumerate(np.argwhere(dt)[:, 1:]):
                assert b[turn, r, c] == 0
                player = int(b[turn + 1, r, c])
                seconds = ts[turn + 1] if len(ts) == len(b) else np.nan
                cell = int(r * b.shape[-1] + c)
                state = {
                    "game": game,
                    "pair": pair,
                    "match": match,
                    "turn": turn,
                    "player": player,
                    "person": codes[order[str(player)]],
                    "seconds": seconds if np.isfinite(seconds) else None,
                    "board": b[turn].tolist(),
                    "cell": cell,
                    "watch": [],
                }
                states[(a, str(game), str(turn))] = state
    watch = read("human-data/watch-exp/final_res.json")
    for w, rounds in enumerate(watch.values()):
        for key, row in rounds.items():
            for count, cell, before, after, rt in row["pred_moves"]:
                b = np.asarray(before)
                turn = str(np.count_nonzero(b))
                ident = (row["batch_metadata"]["arena"], str(tasks[key]), turn)
                if ident not in states:
                    errors["watch_unmatched"] += 1
                    continue
                state = states[ident]
                assert np.array_equal(state["board"], before)
                assert state["cell"] == cell[0] * b.shape[1] + cell[1]
                actions = []
                for val, weight in count.items():
                    i, j = map(int, val.split("-"))
                    actions += [i * b.shape[1] + j] * weight
                if len(actions) != 5 or b.ravel()[actions].any():
                    errors["watch_invalid"] += 1
                    continue
                state["watch"].append([w, actions, rt])
    for method, file in SIM.items():
        p = MODEL / file
        if p.suffix == ".txt":
            src = ast.literal_eval(p.read_text())
        else:
            with p.open("rb") as f:
                src = Simple(f).load()
        for (a, g, t), state in states.items():
            moves = src[a][g][t]["dist"]
            if moves is None:
                errors[method + "_none"] += 1
                continue
            dist = moves if isinstance(moves, list) else [moves]
            legal = list(map(tuple, np.argwhere(np.array(state["board"]) == 0)))
            assert all(pos in dist[0] for pos in legal)
            v = np.stack([[r[pos] for pos in legal] for r in dist])
            state[method] = softmax(v, axis=1).mean(0).astype("float32").tolist()
        del src
        print(method, flush=True)
    good = [s for s in states.values() if all(k in s for k in SIM)]
    print(len(states), len(good), errors, flush=True)
    with gzip.open("states.json.gz", "wt") as f:
        json.dump(good, f, allow_nan=False)
    Path("matches.json").write_text(json.dumps(matches, allow_nan=False))
    Path("rules.json").write_text(json.dumps(rules, indent=2))


if __name__ == "__main__":
    prepare()
