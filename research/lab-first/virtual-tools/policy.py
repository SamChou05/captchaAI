"""Static outcome ranking on disjoint toy layouts."""

import gzip
import json
from collections import defaultdict
from functools import cache
from math import comb
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import replay

SOURCES = ["human", "prior", "ssup"]
VARIANTS = ["BasicAlt", "DoubleLaunch", "TableAlt", "FallingAlt"]


def records(all_human=False):
    with gzip.open("actions.jsonl.gz", "rt") as f:
        rows = [json.loads(v) for v in f]
    if all_human:
        return [v for v in rows if v["source"] == "human"]
    return [v for v in rows if "outcome" in v]


def obj_points(v):
    if v["type"] == "Ball":
        center = np.array(v["position"], float)
        return np.stack([center - v["radius"], center + v["radius"]])
    if v["type"] == "Compound":
        return np.concatenate(v["polys"])
    return np.array(v.get("points", v.get("vertices")), float)


def corners(points):
    return np.array([points.min(0), points.max(0)])


@cache
def geometry(stage, name):
    s = replay.scene(stage, name)
    tools = []
    for k in [1, 2, 3]:
        ps = s["tools"]["obj" + str(k)]
        points = np.concatenate(ps)
        box = corners(points)
        area = 0.0
        for poly in ps:
            x, y = np.array(poly).T
            area += abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) * 0.5
        hi = points[points[:, 1] >= box.mean(0)[1]]
        lo = points[points[:, 1] < box.mean(0)[1]]
        desc = [
            *(box[1] - box[0]),
            area,
            np.ptp(lo[:, 0]),
            np.ptp(hi[:, 0]),
            hi[:, 0].mean() - lo[:, 0].mean(),
        ]
        tools.append((box, desc))
    world = s["world"]
    objects = world["objects"]
    cond = world["gcond"]
    goal = cond["goal"]
    targets = []
    others = []
    fixed = []
    for key, v in objects.items():
        if key.startswith("_"):
            continue
        box = corners(obj_points(v))
        if float(v.get("density", 0)) > 0:
            (
                targets if key in cond.get("objlist", [cond.get("obj")]) else others
            ).append(box)
        elif v["type"] != "Goal":
            fixed.append(box)
    goalbox = corners(obj_points(objects[goal]))
    return (
        tools,
        goalbox,
        [np.stack(b) if b else np.empty((0, 2, 2)) for b in [targets, others, fixed]],
    )


def features(row):
    tools, goal, groups = geometry(row["stage"], row["room"])
    pos = np.array([row["x"], row["y"]])
    tool, shape = tools[row["tool"] - 1]
    bounds = pos + tool
    direction = np.sign(goal.mean(0)[0] - pos[0])
    desc = [*pos, *shape]
    for objects in [goal[None], *groups]:
        if not len(objects):
            desc.extend([600.0] * 9)
            continue
        size = objects[:, 1] - objects[:, 0]
        horizontal = np.maximum(
            objects[:, 0, 0] - bounds[1, 0], bounds[0, 0] - objects[:, 1, 0]
        )
        vertical = bounds[0, 1] - objects[:, 1, 1]
        gap = np.maximum(objects[:, 0] - bounds[1], bounds[0] - objects[:, 1])
        nearest = np.argmin((np.maximum(0, gap) ** 2).sum(1))
        x, y = objects[nearest].mean(0) - pos
        below = (horizontal <= 0) & (vertical >= 0)
        desc.extend(
            [
                x * direction,
                abs(x),
                y,
                *size[nearest],
                horizontal[nearest],
                vertical[nearest],
                min(vertical[below], default=600.0),
                abs(x) / (1 + size[nearest, 0]),
            ]
        )
    return desc


@cache
def weights(n):
    k = min(16, n)
    return np.array(
        [comb(j, k - 1) / comb(n, k) if j >= k - 1 else 0.0 for j in range(n)]
    )


def choose(y, est):
    """Expected pass for highest ranked in 16 uniform draws without replacement, fair ties."""
    idx = np.argsort(est)
    vals = y[idx].astype(float)
    starts = np.r_[0, np.flatnonzero(np.diff(est[idx])) + 1]
    count = np.diff(np.r_[starts, len(idx)])
    groups = np.repeat(np.add.reduceat(vals, starts) / count, count)
    return groups @ weights(len(vals))


def oracle(y, k):
    n = len(y)
    return 1.0 - comb(n - int(y.sum()), k) / comb(n, k)


def matrix():
    rows = records()
    rows = [v for v in rows if v["outcome"] >= 0]
    x = np.array([features(v) for v in rows], np.float32)
    return dict(
        x=x,
        **{
            k: np.array([v[k] for v in rows])
            for k in ("outcome", "stage", "room", "tool", "source", "line")
        },
    )


def report(inp, repeat=40):
    rng = np.random.default_rng(685)
    x = inp["x"]
    y = inp["outcome"]
    src = inp["source"]
    rm = inp["room"]
    tool = inp["tool"]
    train = inp["stage"] == "Original"
    groups = [
        (rm == room) & (tool == k) for room in np.unique(rm[train]) for k in [1, 2, 3]
    ]
    test = (~train) & (src == "prior")
    rooms = np.unique(rm[test])
    raw = defaultdict(list)
    size = {}

    def val(name, func):
        scores = []
        for level in rooms:
            sel = test & (rm == level)
            common = [sel & (tool == j) for j in [1, 2, 3]]
            assert all(c.sum() >= 16 or not c.any() for c in common)
            scores.append(
                [np.mean([func(c) if c.any() else 0.0 for c in common]), func(sel)]
            )
        raw[name].append(scores)

    for budget in [1, 3, 16]:
        val("simulate_" + str(budget), lambda c, budget=budget: oracle(y[c], budget))
    for positive in (False, True):
        name = "success_only" if positive else "with_failures"
        available = (y == 1) if positive else np.ones(len(x), bool)
        splits = [
            [np.flatnonzero(g & available & (src == s)) for s in SOURCES]
            for g in groups
        ]
        num = [min(map(len, t)) for t in splits]
        size[name] = sum(num)
        for run in range(repeat):
            neg = (
                rng.choice(
                    np.flatnonzero(train & (src == "prior") & (y == 0)),
                    3 * sum(num),
                    replace=False,
                )
                if positive
                else np.empty(0, int)
            )
            for j, s in enumerate(SOURCES):
                ids = np.concatenate(
                    [
                        rng.choice(a[j], n, replace=False)
                        for a, n in zip(splits, num, strict=True)
                    ]
                    + [neg]
                )
                clf = ExtraTreesRegressor(
                    n_estimators=64,
                    min_samples_leaf=8,
                    max_features=0.7,
                    random_state=839 + run,
                    n_jobs=1,
                )
                clf.fit(x[ids], y[ids])
                score = np.zeros(len(y))
                score[test] = clf.predict(x[test])
                val(
                    name + "_" + s,
                    lambda index, score=score: choose(y[index], score[index]),
                )
    aggregate = {k: np.mean(v, axis=0) for k, v in raw.items()}
    out = {
        "samples": size,
        "runs": repeat,
        "rooms": list(rooms),
        "per_layout": {k: v.tolist() for k, v in aggregate.items()},
    }
    for i, name in enumerate(("fixed", "free")):
        out[name] = {}
        for group, mask in [
            ("all", np.ones(len(rooms), bool)),
            ("variants", np.isin(rooms, VARIANTS)),
            ("novel", ~np.isin(rooms, VARIANTS)),
        ]:
            selected = {k: v[mask, i] for k, v in aggregate.items()}
            inds = rng.integers(0, mask.sum(), size=(10000, mask.sum()))
            means = {k: v.mean() for k, v in selected.items()}
            ci = {}
            for task in ["with_failures", "success_only"]:
                for ctrl in [
                    task + "_prior",
                    task + "_ssup",
                    "simulate_1",
                    "simulate_3",
                ]:
                    diff = selected[task + "_human"] - selected[ctrl]
                    ci[task + "_vs_" + ctrl] = [
                        diff.mean(),
                        *np.quantile(diff[inds].mean(1), [0.025, 0.975]),
                    ]
            out[name][group] = {"mean_pass": means, "intervals": ci}
    return out


if __name__ == "__main__":
    inputs = matrix()
    result = report(inputs)
    Path("policy.json").write_text(json.dumps(result, indent=2))
