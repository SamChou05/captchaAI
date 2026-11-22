"""Train matched policies and evaluate them on held-out people and levels."""

import gzip
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from features import POLICIES as BASES

POLICIES = BASES + ["endpoint", "endmix"]
DRAWS = 16
FITTED = [
    "open",
    "piece",
    "interior",
    "passes",
    "backward",
    "mixed",
    "optimal",
    "endpoint",
    "endmix",
    "old512",
    "old_plus_open",
    "old_plus_interior",
]
SEED = 147


def extended(st):
    """A slider heuristic. Transfer 3/4 of each action's mass to the furthest
    legal slide of the same car in the same direction, preserving car choice."""
    positions = st["action"]
    base = st["models"][..., [4, 5]]
    end = base * 0.25
    row = np.arange(len(base))
    for col in range(positions.shape[1]):
        v = positions[:, col, None]
        same = (positions // 9 == v // 9) & (
            np.sign(positions % 9 - 4) == np.sign(v % 9 - 4)
        )
        dest = (np.abs(positions % 9 - 4) * same).argmax(1)
        end[row, dest] += base[:, col] * 0.75
    assert np.allclose(end.sum(1), 1)
    st["models"] = np.concatenate([st["models"], end], axis=-1)


def read():
    data = dict(np.load("trials.npz"))
    states = [dict(np.load(f"state/{name}.npz")) for name in data["names"]]
    for st in states:
        extended(st)
    with gzip.open("actions.json.gz", "rt") as fd:
        games = [v for v in json.load(fd).values()]
    a = max(s["action"].shape[1] for s in states)
    nf = states[0]["features"].shape[-1]
    openings = []
    interiors = []
    rng = np.random.default_rng(SEED)
    for j, t in enumerate(games):
        if data["first"][j] >= 0:
            x, i = t[0]
            assert x == 0 and i == data["first"][j]
            openings.append([j, x, i])
        if len(t) > 1:
            for q in rng.choice(
                np.arange(1, len(t)), min(3, len(t) - 1), replace=False
            ):
                x, i = t[q]
                interiors.append([j, x, i])

    def table(entries):
        n = len(entries)
        v = np.array(entries)
        out = {"row": v[:, 0], "selected": v[:, 2], "state": v[:, 1]}
        out["x"] = np.zeros((n, a, nf))
        out["act"] = np.full((n, a), -1)
        out["raw"] = np.zeros((n, a, len(POLICIES)))
        ii = data["board"][v[:, 0]]
        for level, st in enumerate(states):
            ix = ii == level
            ids = v[ix, 1]
            L = st["action"].shape[1]
            out["x"][ix, :L] = st["features"][ids]
            out["act"][ix, :L] = st["action"][ids]
            out["raw"][ix, :L] = st["models"][ids]
        assert (out["act"][np.arange(n), v[:, 2]] >= 0).all()
        out["mask"] = out["act"] >= 0
        return out

    return data, states, table(openings), table(interiors)


def fit(tbl, ix, kind):
    x = tbl["x"][ix]
    any_ = tbl["mask"][ix]
    labels = tbl["selected"][ix]
    n, a, D = x.shape
    X = x.reshape(-1, D)
    choice = kind == "piece"
    if choice:
        pieces = tbl["act"][ix] // 9
        allowed = pieces == pieces[np.arange(n), labels, None]
    if kind in ["open", "interior", "passes"]:
        y = np.eye(a)[labels]
    elif not choice:
        y = tbl["raw"][ix, :, POLICIES.index(kind)]
    # Positive ridge avoids separation when the target is always an optimal action.
    lam = 2.0

    def fn(b):
        z = (X @ b).reshape(n, a)
        z[~any_] = -1e5
        mx = z.max(1, keepdims=True)
        exp = np.exp(z - mx)
        den = exp.sum(1, keepdims=True)
        lz = mx + np.log(den)
        pr = exp / den
        if choice:
            mass = pr * allowed
            yes = mass.sum(1, keepdims=True)
            val = -np.log(yes).sum()
            diff = pr - mass / yes
        else:
            val = -(y * (z - lz)).sum()
            diff = pr - y
        return val + lam * np.dot(b, b) / 2, X.T @ diff.ravel() + lam * b

    m = minimize(
        fn,
        np.zeros(D),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 50, "ftol": 1e-9},
    )
    return m.x


def build(d, opens, later):
    rng = np.random.default_rng(6781)
    ext = np.random.default_rng(7891)
    joint = {
        k: np.concatenate([opens[k], later[k]])
        for k in ["x", "selected", "mask", "act"]
    }
    offset = len(opens["x"])
    params = np.zeros((3, 3, len(FITTED), DRAWS, opens["x"].shape[-1]))
    history = np.zeros((3, 3, opens["x"].shape[-1]))
    for hold in range(3):
        for fold in range(3):
            ready = (d["panel"] != hold) & (d["fold"][d["board"]] != fold)
            o = np.flatnonzero(ready[opens["row"]])
            t = np.flatnonzero(ready[later["row"]])
            passes = o[d["opt"][opens["row"][o]]]
            history[hold, fold] = fit(opens, o, "open")
            for i in range(DRAWS):
                ix = rng.choice(o, 128, replace=False)
                alternate = rng.choice(t, 128, replace=False)
                valid = rng.choice(passes, 128, replace=False)
                history_ix = ext.choice(t, 640, replace=False)
                for n, k in enumerate(FITTED):
                    src, which = (
                        (later, alternate)
                        if k == "interior"
                        else (opens, valid if k == "passes" else ix)
                    )
                    if k.startswith("old"):
                        which = history_ix[:512] + offset
                        if k == "old_plus_open":
                            which = np.r_[which, ix]
                        if k == "old_plus_interior":
                            which = history_ix + offset
                        src = joint
                        k = "open"
                    params[hold, fold, n, i] = fit(src, which, k)
    return params, history


def probabilities(X, acts, b):
    val = X.reshape(-1, X.shape[-1]).astype(np.float32) @ b.astype(np.float32).T
    v = val.reshape(*X.shape[:-1], len(b))
    mask = acts >= 0
    v[~mask] = -np.inf
    return softmax(v, axis=-2)


def optimal_roll(st, p, index):
    """Exact chance of solving by the shortest number of moves and within two extra.

    Goal is any state where the red car has a clear exit. Exclude transitions to
    states outside the reachable shortest+2 corridor. Since all moves are reversible,
    each step costs 0, 1, or 2 extra moves relative to the shortest solution.
    """
    lookup = np.full(len(st["id"]) + 2, -1)
    lookup[index] = np.arange(len(index))
    lookup[-2] = -2
    dest = lookup[st["to"][index]]
    d = st["left"][index]
    excess = (np.r_[d, 0, 0][dest] + 1) - d[:, None]
    excess[dest == -1] = 3
    n = len(index)
    v = np.zeros((3, n + 2, p.shape[-1]), np.float32)
    v[:, -2] = 1
    for length in range(1, int(d.max()) + 3):
        for slack in range(3):
            j = np.flatnonzero((d == length - slack) & (d > 0))
            if len(j) == 0:
                continue
            q = slack - excess[j]
            values = v[q.clip(0, 2), dest[j]]
            values[q < 0] = 0
            v[slack, j, :] = np.einsum("ijk,ijk->ik", p[j], values, optimize=False)
    return v[[0, 2], 0].T


def agent_scores(st, b):
    rows = st["left"] + st["start"] <= st["left"][0] + 2
    idx = np.flatnonzero(rows)
    values = st["features"][idx]
    act = st["action"][idx]
    fixed = st["models"][idx]
    pp = optimal_roll(st, fixed, idx)
    assert np.allclose(pp[1], 1.0)
    parts = [pp]
    opening = [fixed[0]]
    for offset in range(0, len(b), 32):
        q = probabilities(values, act, b[offset : offset + 32])
        score = optimal_roll(st, q, idx)
        parts.append(score)
        opening.append(q[0])
    return np.concatenate(opening, axis=-1).T, np.concatenate(parts)


def metrics(tbl, index, b):
    x = tbl["x"][index]
    act = tbl["act"][index]
    move = tbl["selected"][index]
    fixed = tbl["raw"][index]
    calculated = probabilities(x, act, b)
    probs = np.concatenate([fixed, calculated], -1)
    # 1% uniform lapse for all methods, including the hard shortest-path solver.
    probs = 0.99 * probs + 0.01 * fixed[:, :, [0]]
    true = probs[np.arange(len(move)), move, :]
    top = np.isclose(probs, probs.max(1, keepdims=True), rtol=1e-7, atol=1e-10)
    acc = top[np.arange(len(move)), move, :] / top.sum(1)
    cars = act // 9
    pp = np.stack([(probs * (cars == i)[:, :, None]).sum(1) for i in range(9)], axis=1)
    lead = np.isclose(pp, pp.max(1, keepdims=True), rtol=1e-7, atol=1e-10)
    actual = cars[np.arange(len(move)), move]
    ca = lead[np.arange(len(move)), actual] / lead.sum(1)
    closs = -np.log(pp[np.arange(len(move)), actual])
    threshold = np.partition(probs, -3, axis=1)[:, [-3], :]
    over = probs > threshold
    ties = probs == threshold
    chosen = over + (3 - over.sum(1, keepdims=True)) / ties.sum(1, keepdims=True) * ties
    coverage = chosen[np.arange(len(move)), move]
    return np.stack([-np.log(true), acc, ca, closs, coverage], axis=-1)


def pack(z):
    # Dimension 0 is strategy. Fixed-size methods repeated without retraining.
    n = len(POLICIES)
    T = np.repeat(z[: n + 1, None, ...], DRAWS, axis=1)
    P = z[n + 1 :].reshape(len(FITTED), DRAWS, *z.shape[1:])
    return np.concatenate([T, P], axis=0)


def main():
    d, states, opening, later = read()
    params, history = build(d, opening, later)
    names = ["raw_" + x for x in POLICIES] + ["history"] + FITTED
    a = opening["act"].shape[1]
    outs = np.zeros((3, len(states), len(names), DRAWS, a), np.float32)
    success = np.zeros((3, len(states), len(names), DRAWS, 2), np.float32)
    answer = {
        k: np.full((len(d["worker"]), len(names), 5), np.nan)
        for k in ["opening", "later"]
    }
    for h in range(3):
        for f in range(3):
            b = params[h, f]
            b = np.vstack([history[h, f], b.reshape(-1, b.shape[-1])])
            for i in np.flatnonzero(d["fold"] == f):
                p, v = agent_scores(states[i], b)
                outs[h, i, :, :, : p.shape[1]] = pack(p)
                success[h, i] = pack(v)
            for k, t in [("opening", opening), ("later", later)]:
                ok = (d["panel"] == h) & (d["fold"][d["board"]] == f)
                ix = np.flatnonzero(ok[t["row"]])
                score = metrics(t, ix, b)
                rr = t["row"][ix]
                pred = pack(score.transpose(1, 0, 2)).mean(1).transpose(1, 0, 2)
                for j in np.unique(rr):
                    answer[k][j] = pred[rr == j].mean(0)
            print("panel", h, f, flush=True)
    np.savez_compressed(
        "players.npz", names=names, open_probs=outs, success=success, **answer
    )


if __name__ == "__main__":
    main()
