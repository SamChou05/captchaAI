"""Audit the engine and estimate handoff timing and partner-selection utility."""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from engine import AGENTS, MOVE, action, key, keydict
from handoff import GRID, HORIZON, TILE, TRIALS, room, run, scripted, shortest, start

# One fresh visual observer. Board order is fixed in handoff.TRIALS.
OBSERVER_MOVES = ["LDLUI", "RUI.", "LDLUI", "RUI", "RUI", "LUI."]


def held(p):
    return p.held_object.name if p.held_object else None


def snapshots(kitchen, rows):
    """Verify the published trajectories and collect fresh pickups before scoring."""
    ticks = handovers = 0
    cases = defaultdict(list)
    for r in rows:
        assert r["map"] == GRID
        h = r["human"]
        state = kitchen.initial()
        assert key(state) == keydict(r["states"][0])
        for t, pair in enumerate(r["actions"], 1):
            aa = [action(m) for m in pair]
            assert aa[1 - h] == kitchen.partner(state, r["agent"], 1 - h)
            before = state
            state, rew, _ = kitchen.game.get_state_transition(state, aa)
            assert key(state) == keydict(r["states"][t])
            assert rew == 4 * r["rewards"][t - 1]
            ticks += 1
            if t + HORIZON > len(r["actions"]) or any(
                held(p) == "soup" for p in before.players
            ):
                continue
            if {held(p) for p in state.players} != {"onion", "soup"}:
                continue
            carrier = next(p for p in state.players if held(p) == "soup")
            if carrier.position != TILE:
                continue
            handovers += 1
            if carrier is state.players[h]:
                continue
            people, loose = key(state)
            ordered = ((people[h], people[1 - h]), loose)
            cases[ordered].append((r, t))
    print(
        f"{len(rows)} episodes, {ticks} ticks verified, {handovers} handovers in either role"
    )
    return cases


def coverage(records):
    counts = [
        len({r["participant"] for r, t in records if r["agent"] == a}) for a in AGENTS
    ]
    return min(counts), sum(counts)


def extract(kitchen, cases, side):
    available = {k: v for k, v in cases.items() if k[0][0][0] == (side, 1)}
    k = max(available, key=lambda k: coverage(available[k]))
    assert k == key(start(kitchen, side))
    records = {}
    for r, t in cases[k]:
        h = r["human"]
        moves = [action(v[h]) for v in r["actions"][t : t + HORIZON]]
        state = start(kitchen, side)
        # Seat normalization must preserve the recorded partner's action, resulting
        # state and reward at every step, including simultaneous interactions.
        for j, move in enumerate(moves, t):
            partner = kitchen.partner(state, r["agent"], 1)
            assert partner == action(r["actions"][j][1 - h])
            state, rew, _ = kitchen.game.get_state_transition(state, (move, partner))
            people, items = keydict(r["states"][j + 1])
            assert key(state) == ((people[h], people[1 - h]), items)
            assert rew == 4 * r["rewards"][j]
        _, finish = run(kitchen, side, r["agent"], moves)
        ts = r["times"]
        elapsed = ts[t + finish - 1] - ts[t - 1] if finish else None
        records.setdefault(
            r["participant"],
            {
                "cost": finish or HORIZON + 1,
                "elapsed": elapsed,
                "duration": ts[t + HORIZON - 1] - ts[t - 1],
                "agent": r["agent"],
            },
        )
    costs = [
        np.array([v["cost"] for v in records.values() if v["agent"] == m])
        for m in AGENTS
    ]
    seconds = [v["elapsed"] for v in records.values() if v["elapsed"] is not None]
    duration = np.median([v["duration"] for v in records.values()])
    interval = wilson(len(seconds), len(records))
    print(
        f"Side {side} has {len(cases[k])} matches, {len(seconds)}/{len(records)} first visits passed, "
        f"Wilson 95% {interval}, median pass {np.median(seconds):.3f}s, median window {duration:.3f}s"
    )
    print("  costs", dict(zip(AGENTS, [x.tolist() for x in costs])))
    return costs, set(records)


def wilson(passes, n):
    z = 1.96
    p = passes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(center - radius, 3), round(center + radius, 3)]


def simulated(kitchen, agent, other, delay=0, stride=1):
    def policy(state, t):
        if t < delay or (t - delay) % stride != 0:
            return MOVE[4]
        if other in AGENTS:
            return kitchen.partner(state, other, 0)
        return shortest(kitchen, state, avoid=(other == "avoid"))

    _, finish = run(kitchen, 1, agent, policy)
    return finish or HORIZON + 1


def synthetic(kitchen):
    samples = defaultdict(list)
    for partner in AGENTS:
        for name, players in [
            ("self", [partner]),
            ("cross", AGENTS),
            ("shortest", ["shortest"]),
            ("timed cross", AGENTS),
            ("timed routes", ["shortest", "avoid"]),
        ]:
            timings = (
                list(product((0, 2, 4), (1, 2, 3)))
                if name.startswith("timed")
                else [(0, 1)]
            )
            costs = [
                simulated(kitchen, partner, p, d, s)
                for p in players
                for d, s in timings
            ]
            samples[name].append(np.array(costs))
    return samples


def observed(costs):
    return (np.asarray(costs)[:, None] <= np.arange(1, HORIZON + 1)).astype(float)


def score(forecast, actual):
    """Score selecting the fastest partner, and predicting the completion CDF."""
    expected = 1 + (1 - forecast).sum(axis=1)
    chosen = np.isclose(expected, np.min(expected))
    actual_means = np.array([np.mean(a) for a in actual])
    selection = actual_means[chosen].mean()
    crps = np.mean(
        [
            ((observed(a) - cdf) ** 2).sum(axis=1).mean()
            for cdf, a in zip(forecast, actual)
        ]
    )
    return np.array([selection, crps])


def partitions(values, n):
    for idx in combinations(range(len(values)), n):
        pred = observed(values[list(idx)]).mean(axis=0)
        test = np.delete(values, idx)
        yield pred, test


def utility(kitchen, people):
    forecasts = {}
    print("Left state, mean held-out completion cost of selected partner and CDF score")
    for name, samples in synthetic(kitchen).items():
        forecasts[name] = np.array([observed(group).mean(axis=0) for group in samples])
        print(name, score(forecasts[name], people).round(3))
    for n in (1, 2, 3):
        results = defaultdict(list)
        for arms in product(*(partitions(v, n) for v in people)):
            preds, test = zip(*arms)
            pred = np.array(preds)
            pooled = np.broadcast_to(pred.mean(axis=0), pred.shape)
            results["human per partner"].append(score(pred, test))
            results["human pooled"].append(score(pooled, test))
            prior = forecasts["timed routes"]
            results["50:50 routes and human per partner"].append(
                score((prior + pred) / 2, test)
            )
            results["50:50 routes and human pooled"].append(
                score((prior + pooled) / 2, test)
            )
        for name, values in results.items():
            print(n, len(values), name, np.mean(values, axis=0).round(3))


def main(cache):
    kitchen = room(cache)
    rows = json.loads((cache / "rows.json").read_text())
    cases = snapshots(kitchen, [r for r in rows if r["layout"] == "cramped_room"])
    left, lp = extract(kitchen, cases, 1)
    _, rp = extract(kitchen, cases, 3)
    print("Distinct people across both sides", len(lp | rp))
    for name, seq in [
        ("visual reader", OBSERVER_MOVES),
        ("fixed detour", ["DURUI" if x == 1 else "DULUI" for x, _ in TRIALS]),
        ("straight", ["RUI" if x == 1 else "LUI" for x, _ in TRIALS]),
    ]:
        print(
            name,
            [scripted(kitchen, i, m.ljust(HORIZON, "."))[1] for i, m in enumerate(seq)],
        )
    utility(kitchen, left)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
