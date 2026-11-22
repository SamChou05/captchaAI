import csv
import json
import re
from pathlib import Path

import numpy as np

B = 2000


def boot(d):
    n = len(d["names"])
    ids = int(d["worker"].max()) + 1
    rng = np.random.default_rng(411)
    return np.vstack([np.ones(ids), rng.exponential(size=(B, ids))]), np.vstack(
        [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), B)]
    )


def target(d, w, t, what):
    val = np.zeros((len(w), len(d["names"])))
    for l in range(len(d["names"])):
        ix = (d["board"] == l) & (d["panel"] == t)
        us = w[:, d["worker"][ix]]
        val[:, l] = (us @ d[what][ix]) / us.sum(1)
    return val


def interval(v):
    return [float(v[0]), *map(float, np.quantile(v[1:], [0.025, 0.975]))]


def moves(d, p):
    people, boards = boot(d)
    estimates = {}
    for stage in ["opening", "later"]:
        selected = p[stage]
        values = np.zeros((len(boards), selected.shape[1] * selected.shape[2]))
        for i, uid in enumerate(d["names"]):
            idx = (d["board"] == i) & np.isfinite(selected[:, 0, 0])
            w = people[:, d["worker"][idx]]
            w = w / w.sum(1, keepdims=True)
            values += (w @ selected[idx].reshape(idx.sum(), -1)) * boards[:, i, None]
        scores = (values / len(d["names"])).reshape(
            len(boards), len(p["names"]), selected.shape[2]
        )
        x = dict(zip(p["names"], scores.transpose(1, 0, 2)))
        estimates[stage] = dict(
            names=["nll", "move_accuracy", "car_accuracy", "car_nll", "top3"],
            values={k: v[0].tolist() for k, v in x.items()},
            old_plus_minus={
                k: [interval(y) for y in (x["old_plus_open"] - v).T]
                for k, v in x.items()
                if k.startswith("old")
            },
            opening_minus={
                k: [interval(y) for y in (x["open"] - v).T] for k, v in x.items()
            },
        )
    return estimates


def pairs(d):
    L = np.array([int(s.split("_")[-1]) - 2 for s in d["names"]])
    fold = d["fold"]
    return np.where(
        np.triu((L[:, None] == L[None, :]) & (fold[:, None] == fold[None, :]), k=1)
    )


def aggregate(mass, y, scores, i, j):
    # scores has shape (level, methods, draws).
    p = scores
    prob = np.clip(p, 0.0, 1.0)
    bs = (mass @ (prob**2).mean(-1) + (mass * y) @ (1 - 2 * prob.mean(-1))) / mass.sum(
        1, keepdims=True
    )
    # Ties share the two levels uniformly; stable for exactly optimal solver.
    a = p[i]
    b = p[j]
    ties = np.isclose(a, b, rtol=1e-6, atol=1e-30)
    pref = np.where(ties, 0.5, (a > b).astype(float)).mean(-1)
    wt = mass[:, i] * mass[:, j]
    z = (wt * y[:, i]) @ pref + (wt * y[:, j]) @ (1.0 - pref)
    return np.stack([bs, z / wt.sum(1, keepdims=True)], axis=-1)


def format_scores(names, r, base, reference=None):
    vals = {name: r[:, k] for k, name in enumerate(names)}
    ans = dict(
        names=["brier", "selected_level_success"],
        result={k: v[0].tolist() for k, v in vals.items()},
    )
    if reference is None:
        reference = [base]
    for target in reference:
        ans[target + "_minus"] = {
            k: [interval(x) for x in (vals[target] - v).T] for k, v in vals.items()
        }
    return ans


def trial(d, p):
    w, z = boot(d)
    i, j = pairs(d)
    names = p["names"]
    result = dict(pairs=len(i))
    for task, pos in [("shortest", 0), ("plus2", 1), ("solved", 1)]:
        outs = []
        for t in range(3):
            real = target(d, w, t, task)
            s = p["success"][t, :, :, :, pos]
            outs.append(aggregate(z, real, s, i, j))
        result[task] = format_scores(names, np.mean(outs, axis=0), "open")
    return result


def parse_model(d):
    fi = Path("packet/answers.csv")
    m = json.load(open("packet_map.json"))
    order = {k: j for j, k in enumerate(d["names"])}
    keys = "ABCDEFGHR"
    data = {}
    with fi.open() as f:
        for uid, play, person, difficulty in csv.reader(f):
            codes = []
            for v in [play, person]:
                assert re.fullmatch(r"[A-HR][+-][1234]", v)
                codes.append(9 * keys.index(v[0]) + 4 + int(v[1:]))
            ids = order[m[uid]]
            data[ids] = [*codes, int(difficulty) / 100]
    assert len(data) == 70
    return np.array([data[j] for j in range(len(data))])


def sensitivity(d, p):
    m = parse_model(d)
    ns = len(d["names"])
    model = np.zeros((ns, 2), int)
    allowed = np.zeros((ns, 2), bool)
    optimal = np.zeros_like(allowed)
    for k, name in enumerate(d["names"]):
        raw = np.load("state/" + name + ".npz")
        actions = raw["action"][0]
        for j, code in enumerate(m[k, :2]):
            choices = np.flatnonzero(actions == code)
            model[k, j] = choices[0] if len(choices) else -2
            if len(choices):
                allowed[k, j] = True
                optimal[k, j] = raw["features"][0, choices[0], 0]
    report = dict(
        n=ns,
        legal=allowed.sum(0).tolist(),
        optimal=optimal.sum(0).tolist(),
        human_cold={},
    )
    for role, keep in [
        ("first", d["order"] == 0),
        ("all", np.ones(len(d["order"]), bool)),
    ]:
        pred = model[d["board"][keep]]
        answers = pred == d["first"][keep, None]
        report["human_cold"][role] = dict(
            n=int(keep.sum()), model_move_match=answers.mean(0).tolist()
        )
    return report


if __name__ == "__main__":
    d = dict(np.load("trials.npz"))
    p = dict(np.load("players.npz"))
    ans = dict(imitation=moves(d, p), rollout=trial(d, p), codex=sensitivity(d, p))
    print(json.dumps(ans, indent=2))
