"""Construct the two frozen scene cohorts and blinding keys."""

import json
import random
from collections import Counter
from itertools import combinations, groupby

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

CODES = {
    "left": "sl",
    "right": "sr",
    "camera_l": "yl",
    "camera_r": "yr",
    "forward": "f",
    "backward": "b",
    "camera_up": "pu",
    "camera_down": "pd",
}
SIDES = ("left", "right")


def table(source, name):
    with (source / f"{name}.jsonl").open() as handle:
        return {row["pair_id"]: row for row in map(json.loads, handle)}


def eligible(row):
    return (
        row["actions"][0] in CODES
        and len(set(row["actions"][:4])) == 1
        and row["frames_per_action"] == 8
        and row["num_frames"] == 184
    )


def blinded(trials, rng):
    """Assign one candidate per scene to each context and shuffle independently."""
    for reader in (1, 2):
        order = trials.copy()
        rng.shuffle(order)
        for i, (pid, first_side, block) in enumerate(order, 1):
            side = (
                first_side
                if reader == 1
                else ("right" if first_side == "left" else "left")
            )
            yield {
                "reader": reader,
                "qid": f"Q{i:02d}",
                "pair_id": pid,
                "side": side,
                "block": block,
            }


def balanced(manifest):
    rng = random.Random(192702)
    pool = [row for row in manifest.values() if eligible(row)]
    rng.shuffle(pool)
    counts = Counter()
    seen = set()
    selected = []
    for row in pool:
        cmd = row["actions"][0]
        if counts[cmd] < 8 and row["scene_id"] not in seen:
            counts[cmd] += 1
            seen.add(row["scene_id"])
            selected.append(row)
    assert len(selected) == 64
    trials = []
    for cmd in CODES:
        sides = list(SIDES) * 4
        rng.shuffle(sides)
        trials.extend(
            (r["pair_id"], sides.pop(), None)
            for r in selected
            if r["actions"][0] == cmd
        )
    return list(blinded(trials, rng))


def models(row):
    return tuple(sorted(row[side]["model"] for side in SIDES))


def winner(row):
    return row[row["label"]["action"]]["model"]


def order(row):
    return [a for a, _ in groupby(row["actions"])]


def matched(bench, groups, used):
    rows = [
        row
        for pid, row in bench.items()
        if groups[pid] not in used and eligible(row) and row["label"]["action"] in SIDES
    ]
    edges = [
        (a, b)
        for a, b in combinations(rows, 2)
        if groups[a["pair_id"]] != groups[b["pair_id"]]
        and a["actions"][0] == b["actions"][0]
        and models(a) == models(b)
        and winner(a) != winner(b)
    ]
    rng = random.Random(192703)
    group_ids = sorted({groups[r["pair_id"]] for edge in edges for r in edge})
    incidence = np.zeros((len(group_ids), len(edges)))
    objectives = []
    for index, (a, b) in enumerate(edges):
        for r in (a, b):
            incidence[group_ids.index(groups[r["pair_id"]]), index] = 1
        objectives.append(
            (
                1,
                a["actions"] == b["actions"],
                order(a) == order(b),
                a["trajectory_family"] == b["trajectory_family"],
                rng.randrange(100000),
            )
        )

    # Choose disjoint blocks, optimizing each criterion subject to the preceding optima.
    constraints = [LinearConstraint(incidence, 0, 1)]
    for objective in np.array(objectives).T:
        outcome = milp(
            -objective,
            integrality=np.ones(len(edges)),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"mip_rel_gap": 0},
        )
        if not outcome.success:
            raise RuntimeError(outcome.message)
        value = round(-outcome.fun)
        constraints.append(LinearConstraint(objective, value, value))

    trials = []
    for block, ix in enumerate(np.flatnonzero(outcome.x > 0.5)):
        candidates = list(models(edges[ix][0]))
        rng.shuffle(candidates)
        # A single reader judges the same generator across both scenes of a block.
        for row in edges[ix]:
            first = "left" if row["left"]["model"] == candidates[0] else "right"
            trials.append((row["pair_id"], first, block))
    return list(blinded(trials, rng))


def subsequent_starts(row):
    """Choose two more 32-frame windows at the onset of distinct eligible runs."""
    starts = []
    pos = 0
    for action, group in groupby(row["actions"]):
        duration = len(list(group)) * row["frames_per_action"]
        if duration >= 32 and action in CODES:
            starts.append(pos)
        pos += duration
    assert starts[0] == 0 and len(starts) >= 3
    mid = min(starts[1:-1], key=lambda start: abs(start + 16 - pos / 2))
    return mid, starts[-1]


def temporal_extension(bench, challenge):
    rows = sorted(
        (r for r in challenge if r["reader"] == 1),
        key=lambda r: (r["block"], r["pair_id"]),
    )
    for phase, name in enumerate(("middle", "late")):
        rng = random.Random(192704 + phase)
        trials = []
        for block, members in groupby(rows, key=lambda r: r["block"]):
            swap = rng.choice((False, True))
            for r in members:
                side = r["side"]
                if swap:
                    side = "right" if side == "left" else "left"
                trials.append((r["pair_id"], side, block))
        for row in blinded(trials, rng):
            start = subsequent_starts(bench[row["pair_id"]])[phase]
            yield {"cohort": name, **row, "start": start}


def design(source):
    groups = {
        pid: row["group_id"] for pid, row in table(source, "scene_groups").items()
    }
    initial = balanced(table(source, "manifest"))
    used = {groups[r["pair_id"]] for r in initial}
    assert len(used) == 64
    bench = table(source, "bench")
    challenge = matched(bench, groups, used)
    assert len({groups[r["pair_id"]] for r in challenge}) == 54
    key = [
        {"cohort": name, **row, "start": 0}
        for name, rows in (("balanced", initial), ("matched", challenge))
        for row in rows
    ]
    return key + list(temporal_extension(bench, challenge))


def paired_key(source):
    rng = random.Random(192706)
    p = [r for r in design(source) if r["cohort"] == "matched" and r["reader"] == 1]
    flips = {
        block: rng.choice((False, True)) for block in sorted({r["block"] for r in p})
    }
    rng.shuffle(p)
    rows = []
    for i, r in enumerate(p, 1):
        side = r["side"]
        if flips[r["block"]]:
            side = "right" if side == "left" else "left"
        rows.append(
            {
                "qid": f"Q{i:02d}",
                "pair_id": r["pair_id"],
                "block": r["block"],
                "A": side,
                "B": "right" if side == "left" else "left",
            }
        )
    return rows
