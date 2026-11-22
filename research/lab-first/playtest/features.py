"""Compute state features, bounded forward and backward subgoal-based play policies."""

import json
import time
from pathlib import Path

import numpy as np

from graph import bitset, red

POLICIES = ["uniform", "optimal", "noisy_opt", "bounded", "backward", "mixed"]


def backward(state, fixed, book, actions, gamma=0.10):
    # Enumerate unblocking subgoals in the unchanged state. Exploit cycles by trying again,
    # and distribute early-stopping mass over all legal moves. Similar to Olieslagers et al.
    pos = [int(v) for v in state]
    geom = [b[x] for b, x in zip(book, pos)]
    ranges = []
    for i, (axis, line, size) in enumerate(fixed):
        allowed = len(book[i])
        aligned = [j for j, v in enumerate(fixed) if j != i and v[:2] == [axis, line]]
        before = sum(fixed[j][2] for j in aligned if pos[j] < pos[i])
        after = sum(fixed[j][2] for j in aligned if pos[j] > pos[i])
        ranges.append(range(before, allowed - after))
    cache = {}

    def obligations(action):
        if action in cache:
            return cache[action]
        i, move = divmod(action, 9)
        start = pos[i]
        dst = pos[i] + move - 4
        path = 0
        for k in range(min(start, dst), max(start, dst) + 1):
            path |= book[i][k]
        path ^= geom[i]
        children = []
        for j in range(9):
            if not (geom[j] & path):
                continue
            opts = []
            for k in ranges[j]:
                if book[j][k] & path:
                    continue
                if fixed[j][:2] == fixed[i][:2] and (k - start) * (pos[j] - start) < 0:
                    continue
                opts.append(j * 9 + 4 + k - pos[j])
            if not opts:
                children = None
                break
            children.append(tuple(opts))
        cache[action] = children
        return children

    first = 9 * red + 4 + 4 - pos[red]
    leaf = {}
    blocked = 0.0
    calls = 0

    def dfs(action, route, prob):
        nonlocal blocked, calls
        calls += 1
        if action in route or len(route) > 10 or calls > 5000:
            blocked += prob
            return
        subgoals = obligations(action)
        if subgoals is None:
            blocked += prob
            return
        if len(subgoals) == 0:
            leaf[action] = leaf.get(action, 0) + prob
            return
        share = prob * (1 - gamma) / len(subgoals)
        path = route + (action,)
        for group in subgoals:
            options = [x for x in group if obligations(x) is not None]
            if not options:
                blocked += share
                continue
            for x in options:
                dfs(x, path, share / len(options))

    dfs(first, (), 1.0 - gamma)
    y = np.array([leaf.get(int(a), 0) for a in actions])
    bad = max(0, 1 - y.sum() - blocked)
    y += bad / len(y)
    if not y.sum():
        y += 1
    return y / y.sum(), calls


def solve_graph(name, observations):
    d = dict(np.load(Path("graph", name + ".npz")))
    fixed = d["fixed"].tolist()
    book, _ = bitset(fixed)
    # Geometric heuristic used by bounded planning. No human labels.
    position = d["states"]
    vgoal = fixed[red][1]
    hor = position[:, red]
    blocks = np.zeros((len(hor), 9), bool)
    for i, (vertical, line, length) in enumerate(fixed):
        if vertical:
            blocks[:, i] = (
                (line > hor)
                & (position[:, i] <= vgoal)
                & (position[:, i] + length > vgoal)
            )
    initial = -(blocks.sum(1) + 0.1 * (4 - hor))
    initial[d["left"] == 0] = 2.0
    best = initial.copy()
    for _ in range(2):
        best = np.maximum(
            initial, np.maximum.reduceat(best[d["dst"]], d["offsets"][:-1]) - 0.25
        )
    valid = d["left"] + d["from_start"] <= d["left"][0] + 2
    for game in observations:
        if game["valid"] and game["usable"]:
            for s, _, n, *_ in game["trajectory"]:
                valid[s] = True
                valid[n] = True
    valid[d["left"] == 0] = False
    ids = np.flatnonzero(valid)
    nlen = np.diff(d["offsets"])[ids]
    actions = np.full((len(ids), nlen.max()), -1, "int8")
    destination = np.full(actions.shape, -1, "int32")
    loc = np.full(len(position), -1, "int32")
    loc[ids] = np.arange(len(ids))
    loc[d["left"] == 0] = -2
    for a, k in enumerate(ids):
        sl = slice(d["offsets"][k], d["offsets"][k + 1])
        actions[a, : nlen[a]] = d["act"][sl]
        destination[a, : nlen[a]] = d["dst"][sl]
    clean = actions >= 0
    start = ids[:, None]
    dt = destination
    v = d["left"][dt] - d["left"][start]
    piece = actions // 9
    shift = actions % 9 - 4
    far = np.zeros_like(clean)
    aop = np.zeros_like(actions, "float32")
    size = np.zeros(len(ids))
    for i, x in enumerate(ids):
        code = actions[i, : nlen[i]]
        mag = (code % 9) - 4
        vals = set(code.tolist())
        far[i, : len(code)] = [
            (int(c) + int(d)) not in vals for c, d in zip(code, np.sign(mag))
        ]
        p, n = backward(position[x], fixed, book, code)
        aop[i, : len(p)] = p
        size[i] = n
    bridge = best[dt] - best[start]
    inst = initial[dt] - initial[start]
    multiplicity = nlen[:, None]
    optimal = (v < 0) * clean

    def freq(x):
        p = x * clean
        return p / np.maximum(p.sum(1, keepdims=True), 1e-9)

    noisy = freq(np.exp(-1.2 * v.astype(float)))
    bounded = freq(np.exp(1.5 * bridge.clip(-3, 3)))
    uniform = freq(np.ones_like(aop))
    mix = (aop + bounded + noisy) / 3
    strategies = np.stack([uniform, freq(optimal), noisy, bounded, aop, mix], axis=-1)
    x = np.stack(
        [
            v < 0,
            v > 0,
            np.log(0.1 + aop * multiplicity),
            actpositive(aop, multiplicity),
            bridge.clip(-2, 2),
            inst.clip(-2, 2),
            piece == red,
            blocks[start, piece],
            abs(shift) / 2,
            shift == 1,
            shift == -1,
            far,
            d["fixed"][piece, 0],
            (d["left"][dt] <= 2) & optimal,
        ],
        -1,
    )
    x *= clean[..., None]
    return dict(
        id=ids,
        action=actions,
        to=loc[dt],
        features=x.astype("float32"),
        models=strategies.astype("float32"),
        left=d["left"][ids],
        start=d["from_start"][ids],
        b=blocks[ids].sum(1),
        aosize=size,
        nstates=len(d["states"]),
    )


def actpositive(p, n):
    return p * n > 1


if __name__ == "__main__":
    root = Path("state")
    root.mkdir(exist_ok=True)
    traces = json.load(open("traces.json"))
    tic = time.monotonic()
    for key, obs in traces.items():
        dst = root / (key + ".npz")
        a = solve_graph(key, obs)
        np.savez_compressed(dst, **a)
        print(key, len(a["id"]), round(time.monotonic() - tic, 1), flush=True)
