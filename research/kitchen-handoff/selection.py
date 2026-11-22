"""Estimate full-game partner utility from short human or simulated opening trials."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Kitchen, action, key, keydict

AGENTS = ["pbt", "ppo_bc", "ppo_sp"]
STAY = (0, 0)
HORIZONS = (2.4, 4.8, 9.6, 19.2)


def count(state, grid):
    return sum(
        item.state[1] for (x, y), item in state.objects.items() if grid[y][x] == "P"
    )


def episode(kitchen, agent, human, partner=None, cooldown=1, delay=0, record=None):
    state = kitchen.initial()
    stats = Counter()
    seen = []
    reward = 0
    first = None
    for t in range(len(record["actions"]) if record else 400):
        predicted = kitchen.partner(state, agent, 1 - human)
        if record is not None:
            a = list(map(action, record["actions"][t]))
            stats["ticks"] += 1
            stats["state_mismatches"] += int(key(state) != keydict(record["states"][t]))
            stats["agent_mismatches"] += int(predicted != a[1 - human])
        else:
            responds = t >= delay and (t - delay) % cooldown == 0
            a = [None, None]
            a[1 - human] = predicted
            a[human] = kitchen.partner(state, partner, human) if responds else STAY
        if a[human] != STAY and first is None:
            first = t
        before = count(state, kitchen.game.terrain_mtx)
        state, points, _ = kitchen.game.get_state_transition(state, a)
        seen.append(max(0, count(state, kitchen.game.terrain_mtx) - before))
        if record is not None:
            stats["reward_mismatches"] += int(points != record["rewards"][t] * 4)
        reward += points
    elapsed = record["times"] if record else np.arange(1, 401) * 0.15
    assert np.all(np.diff(elapsed) >= 0)
    progress = {
        str(sec): sum(seen[: np.searchsorted(elapsed, sec, side="right")])
        for sec in HORIZONS
    }
    first = first if first is not None else len(seen)
    progress.update(
        tick16=sum(seen[:16]),
        since_input=sum(seen[first : first + 16]),
        dishes=int(reward / 20),
    )
    return progress, stats


def run(cache, layout, rows):
    kitchen = Kitchen(cache, layout, rows[0]["map"])
    meta = Counter()
    people = []
    for r in rows:
        observed, audit = episode(kitchen, r["agent"], r["human"], record=r)
        meta.update(audit)
        people.append(
            dict(
                person=r["participant"], human=r["human"], agent=r["agent"], **observed
            )
        )
    assert not any(
        meta[k] for k in ("state_mismatches", "agent_mismatches", "reward_mismatches")
    ), (layout, meta)
    synthetic = []
    for h, ag, pt, cd, delay in product(range(2), AGENTS, AGENTS, [1, 2, 3], [0, 3, 6]):
        result, _ = episode(kitchen, ag, h, partner=pt, cooldown=cd, delay=delay)
        synthetic.append(
            dict(human=h, agent=ag, partner=pt, delay=delay, cooldown=cd, **result)
        )
    return people, synthetic, meta["ticks"]


FEATURES = ("2.4", "4.8", "9.6", "19.2", "tick16", "since_input", "dishes")


def read(root):
    rows = json.loads((root / "rows.json").read_text())
    cells = {}
    count = 0
    with ProcessPoolExecutor(3) as workers:
        layouts = sorted({r["layout"] for r in rows})
        futures = {
            layout: workers.submit(
                run, root, layout, [r for r in rows if r["layout"] == layout]
            )
            for layout in layouts
        }
        for layout, job in futures.items():
            people, auto, ticks = job.result()
            count += ticks
            for h in (0, 1):
                groups = [
                    [r for r in people if r["human"] == h and r["agent"] == ag]
                    for ag in AGENTS
                ]
                synthetic = [
                    [r for r in auto if r["human"] == h and r["agent"] == ag]
                    for ag in AGENTS
                ]
                cells[layout, h] = (groups, baselines(synthetic))
    assert count == 108859
    return cells


def baselines(groups):
    rules = {"uniform": np.full(3, 1 / 3)}
    for j, ag in enumerate(AGENTS):
        rules[ag] = np.eye(3)[j]
    for feature in ["tick16", "dishes"]:
        for method in ["self", "cross", "slowed"]:
            scores = []
            for group in groups:
                if method == "slowed":
                    rows = group
                else:
                    rows = [r for r in group if r["delay"] == 0 and r["cooldown"] == 1]
                    if method == "self":
                        rows = [r for r in rows if r["agent"] == r["partner"]]
                scores.append(np.mean([r[feature] for r in rows]))
            top = np.isclose(scores, np.max(scores))
            rules[method + "_" + feature] = top / top.sum()
    return rules


@lru_cache(None)
def sets(n, k):
    return np.array(list(combinations(range(n), k)))


def chosen(group, feat, k):
    n = len(group)
    soup = np.array([r["dishes"] for r in group])
    s = sets(n, k)
    labels = np.array([r[feat] for r in group])
    progress = labels[s].sum(-1)
    holdout = (soup.sum() - soup[s].sum(-1)) / (n - k)
    return progress, holdout


def expected(groups, feat, k):
    """Choose the best pilot result, then score on its complementary players."""
    arms = [chosen(rows, feat, k) for rows in groups]
    outcomes = []
    total = 0
    for j, (scores, remain) in enumerate(arms):
        rivals = []
        for other, (rscore, _) in enumerate(arms):
            if other == j:
                continue
            a = np.sort(rscore)
            below = np.searchsorted(a, scores, side="left") / len(a)
            eq = np.searchsorted(a, scores, side="right") / len(a) - below
            rivals.append((below, eq))
        # Win outright, share a two-way tie, or share a three-way tie.
        (below1, tie1), (below2, tie2) = rivals
        prob = below1 * below2 + 0.5 * (below1 * tie2 + tie1 * below2) + tie1 * tie2 / 3
        total += prob.mean()
        outcomes.append((prob * remain).mean())
    assert abs(total - 1) < 1e-8
    return sum(outcomes)


def result(cells, k=5, drop=None, features=FEATURES):
    bycell = {}
    for (layout, h), (groups, rules) in cells.items():
        groups = [[r for r in rows if r["person"] != drop] for rows in groups]
        final = np.array([np.mean([r["dishes"] for r in rows]) for rows in groups])
        metrics = {key: float(policy @ final) for key, policy in rules.items()}
        for feature in features:
            metrics["pilot_" + feature] = float(expected(groups, feature, k))
        metrics["best_with_hindsight"] = float(final.max())
        bycell[f"{layout}/{h}"] = metrics
    means = {key: float(np.mean([c[key] for c in bycell.values()])) for key in metrics}
    return means, bycell


def intervals(cells, full):
    cohorts = {}
    for (_, h), (groups, _) in cells.items():
        for j, g in enumerate(groups):
            cohorts.setdefault((h, j), set()).update(r["person"] for r in g)
    assert sum(len(x) for x in cohorts.values()) == len(set.union(*cohorts.values()))
    prefixes = ["pilot_2.4", "pilot_dishes"]
    baselines = [
        "uniform",
        "ppo_bc",
        "self_dishes",
        "cross_dishes",
        "slowed_dishes",
        "self_tick16",
        "cross_tick16",
        "slowed_tick16",
    ]
    pairs = [(k, b) for k in prefixes for b in baselines]
    var = np.zeros(len(pairs))
    for ids in cohorts.values():
        deltas = []
        for i in sorted(ids):
            row, _ = result(cells, drop=i, features=["2.4", "dishes"])
            deltas.append([row[a] - row[b] for a, b in pairs])
        var += np.var(deltas, axis=0) * (len(ids) - 1)
    conf = {}
    for (a, b), v in zip(pairs, var):
        d = full[a] - full[b]
        conf[f"{a} - {b}"] = [d, d - 1.96 * np.sqrt(v), d + 1.96 * np.sqrt(v)]
    return conf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cells = read(parser.parse_args().cache)
    full, bycell = result(cells)
    summary = {k: result(cells, k)[0] for k in (1, 3, 5)}
    print(
        json.dumps(
            {
                "primary": full,
                "intervals": intervals(cells, full),
                "budgets": summary,
                "cells": bycell,
            },
            indent=2,
        )
    )
