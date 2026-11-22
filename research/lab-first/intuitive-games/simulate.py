"""Evaluate the published local policy conditional on each possible opening move."""

import gzip
import json
from pathlib import Path

import numpy as np
from numba import njit


def rules(r):
    return np.array(
        [
            r["N"],
            r["N"] - r["diff-win"],
            r["player1-hv-win"],
            r["player2-hv-win"],
            r["player1-diag-win"],
            r["player2-diag-win"],
            r["N-for-win"],
            r["player1-2pieces"],
            r["player2-2pieces"],
        ]
    )


@njit
def longest(b, r, c, p, s):
    h, w = b.shape
    k = s[p - 1]
    best = 1
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        active = s[3 + p] if dx * dy else s[1 + p]
        if not active:
            continue
        live = 1
        run = 1
        for sign in (-1, 1):
            i = r + sign * dx
            j = c + sign * dy
            growing = True
            while i >= 0 and i < h and j >= 0 and j < w:
                if b[i, j] == 3 - p:
                    break
                if b[i, j] == 0:
                    growing = False
                if growing:
                    run += 1
                live += 1
                i += sign * dx
                j += sign * dy
        if live >= k:
            best = max(best, run)
    return best


@njit
def distribution(b, p, s):
    h, w = b.shape
    x = (h - 1) / 2
    y = (w - 1) / 2
    diag = np.sqrt(x * x + y * y)
    scores = np.full(h * w, -1e6)
    for r in range(h):
        for c in range(w):
            if b[r, c]:
                continue
            j = r * w + c
            dist = np.sqrt((r - x) ** 2 + (c - y) ** 2) / diag
            v = 2.0 ** (1.0 - dist)
            for player in (p, 3 - p):
                k = s[player - 1]
                best = longest(b, r, c, player, s)
                if best >= k:
                    v += 2.0 ** (k + int(player == p))
                elif best >= 2:
                    v += 2.0 ** (best - 0.5 * (player != p))
            scores[j] = v
    if not s[6]:
        m = scores.max()
        for j in range(h * w):
            if scores[j] > 0:
                scores[j] = m * (np.arctan(-scores[j]) + np.pi / 2)
    probs = np.exp(scores - scores.max())
    return probs / probs.sum()


@njit
def outcomes(h, w, cell, s, n, seed):
    np.random.seed(seed)
    res = np.zeros(3)
    for _ in range(n):
        b = np.zeros((h, w), np.int32)
        p = 1
        payoff = 0
        for step in range(h * w):
            j = cell
            if step > 0:
                weights = distribution(b, p, s)
                r = np.random.rand()
                j = np.searchsorted(weights.cumsum(), r)
            i, c = divmod(j, w)
            b[i, c] = p
            if longest(b, i, c, p, s) >= s[p - 1]:
                payoff = 1 if (p == 1) == bool(s[6]) else -1
                break
            if not ((p == 1 and step == 0 and s[7]) or (p == 2 and step == 1 and s[8])):
                p = 3 - p
        res[payoff + 1] += 1
    return res / n


def main():
    ruleset = {int(k): v for k, v in json.loads(Path("rules.json").read_text()).items()}
    with gzip.open("states.json.gz") as f:
        states = json.load(f)
    max_error = 0
    for row in states:
        b = np.array(row["board"], dtype=np.int32)
        pred = distribution(b, row["player"], rules(ruleset[row["game"]]))[
            b.ravel() == 0
        ]
        error = np.max(abs(pred - row["intuitive"]))
        max_error = max(max_error, error)
        if error > 1e-5:
            print(row["game"], row["turn"], error, flush=True)
            raise ValueError("Simulation differs from published policy")
    print("validated", max_error, flush=True)
    result = {}
    for k, rule in ruleset.items():
        h, w = rule["shape"]
        cls = {}
        q = np.zeros((100, 3))
        for a in range(h * w):
            i, j = divmod(a, w)
            key = (min(i, h - 1 - i), min(j, w - 1 - j))
            if h == w:
                key = tuple(sorted(key))
            if key not in cls:
                cls[key] = outcomes(h, w, a, rules(rule), 256, k * 2371 + a)
            q[a] = cls[key]
        result[str(k)] = q
        print(k, len(cls), flush=True)
    np.savez_compressed("continuation.npz", **result)


if __name__ == "__main__":
    main()
