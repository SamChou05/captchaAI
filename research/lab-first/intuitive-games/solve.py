"""Exact best-result move sets on tractable positions of connect-K variants."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def lines(rule, player):
    k = rule["N"] - rule["diff-win"] * (player == 2)
    h, w = rule["shape"]
    dirs = []
    if rule[f"player{player}-diag-win"]:
        dirs.extend([(1, 1), (1, -1)])
    if rule[f"player{player}-hv-win"]:
        dirs.extend([(0, 1), (1, 0)])
    out = []
    for i in range(h):
        for j in range(w):
            for v, u in dirs:
                if 0 <= i + (k - 1) * v < h and 0 <= j + (k - 1) * u < w:
                    out.append(
                        sum(1 << ((i + t * v) * w + j + t * u) for t in range(k))
                    )
    return out


def solver(rule):
    h, w = rule["shape"]
    full = (1 << (h * w)) - 1
    patterns = {v: lines(rule, v) for v in [1, 2]}
    wins = 1 if rule["N-for-win"] else -1

    def active(x, o, p):
        return any(x & mask == mask for mask in patterns[p])

    def play(x, o, p, bit):
        own = x | bit
        if active(own, o, p):
            return wins
        num = (x | o).bit_count()
        if (num == 0 and p == 1 and rule["player1-2pieces"]) or (
            num == 1 and p == 2 and rule["player2-2pieces"]
        ):
            return score(own, o, p)
        return -score(o, own, 3 - p)

    @lru_cache(maxsize=250000)
    def score(x, o, p):
        free = full ^ (x | o)
        if not free:
            return 0
        # All possible lines blocked in both directions.
        if all(o & m for m in patterns[p]) and all(x & m for m in patterns[3 - p]):
            return 0
        best = -1
        while free:
            bit = free & -free
            value = play(x, o, p, bit)
            if value == 1:
                return 1
            best = max(value, best)
            free -= bit
        return best

    def act(state):
        p = state["player"]
        board = np.ravel(state["board"])
        x = sum(1 << int(i) for i in np.flatnonzero(board == p))
        o = sum(1 << int(i) for i in np.flatnonzero(board == 3 - p))
        invalid = active(x, o, p) or active(o, x, 3 - p)
        if invalid:
            return None, None, True
        options = [1 << int(i) for i in np.flatnonzero(board == 0)]
        optimal = None
        if len(options) <= 10:
            v = [play(x, o, p, b) for b in options]
            optimal = [u == max(v) for u in v]
        tactical = [active(x | k, o, p) for k in options] if wins == 1 else None
        return optimal, tactical, False

    return act


def main():
    with gzip.open("states.json.gz") as src:
        states = json.load(src)
    rules = json.loads(Path("rules.json").read_text())
    optimal = np.zeros((len(states), 100), bool)
    tactical = optimal.copy()
    count = 0
    for game, rule in rules.items():
        act = solver(rule)
        for i, row in enumerate(states):
            if row["game"] != int(game):
                continue
            a, b, bad = act(row)
            count += bad
            if a is not None:
                optimal[i, : len(a)] = a
            if b is not None:
                tactical[i, : len(b)] = b
        print(game, flush=True)
    print("invalid terminal positions", count)
    np.savez_compressed("gates.npz", optimal=optimal, tactical=tactical)


if __name__ == "__main__":
    main()
