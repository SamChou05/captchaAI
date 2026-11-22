"""Replay acquisition policies for labeling a fixed collection of video preference pairs."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication"))
import cohorts


def prepare(rows, readers_only=False, baselines=None):
    result = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["group"] == b["group"] and a["prompt"] == b["prompt"]
        pair = {k: np.array([a[k], b[k]]) for k in ["answers", "replicate"]}
        pair.update(
            votes=(a["votes"], b["votes"]),
            group=a["group"],
            prompt=a["prompt"],
            family=a["family"],
            prompt_id=a["prompt_id"],
            ids=[a["id"], b["id"]],
        )
        if readers_only:
            z = np.stack([pair["answers"], pair["replicate"]])
            base = pair["answers"]
        else:
            z = np.array([[a[k], b[k]] for k in ("qwen", "phyjudge", "codex")])
            base = z.mean(0)
        pair.update(base=base, var=z.var(0))
        pair["alternatives"] = {}
        if baselines:
            item = baselines[f"{a['family']}:{a['prompt_id']}"]
            assert (item["left"], item["right"]) == (a["id"], b["id"])
            for k in ("selected", "stack_all", "ridge_all"):
                pair["alternatives"][k] = item["scores"][k]
        result.append(pair)
    return result


def margin(matrix):
    return matrix[0].sum() - matrix[1].sum()


def highest(x):
    return np.flatnonzero(np.isclose(x, x.max(), rtol=0, atol=1e-12))


def both_roles(votes, strict):
    a, b = votes
    for i, j, k, l in cohorts.arrangements(a, b, strict):
        yield [a[i], b[j]], margin(np.array([a[k], b[l]]))


def measure(v, target, taps):
    v = np.atleast_1d(v)
    pick = np.sign(np.round(v, 10))
    actual = np.sign(np.round(target, 10))
    agree = (1 + pick * actual) / 2
    retained = abs(v) >= 1 - 1e-10
    stable = abs(target) >= 1 - 1e-10
    return np.array(
        [
            agree.mean(),
            (pick * target / 6).mean(),
            taps,
            retained.mean(),
            (retained * agree).mean(),
            (retained * stable * (pick == actual)).mean(),
            (retained * stable * (pick != actual)).mean(),
        ]
    )


def choices(pair, strict=True):
    assignments = list(both_roles(pair["votes"], strict))
    if not assignments:
        return None
    h = np.array([a[0] for a in assignments], float)
    target = np.array([a[1] for a in assignments])
    base = pair["base"]
    v = pair["var"]
    m = margin(base)
    side = highest(v[:, 0])
    active = highest(v.ravel())
    sign = np.array([1, -1])[:, None]
    diff = (h - base) * sign
    # Array axes are candidate policies (including tied decisions) by worker assignments.
    control = (pair["replicate"] - base) * sign
    middle = (3 - base) * sign
    opts = {
        "auto": (m, 0),
        "single_codex": (margin(pair["answers"]), 0),
        "second_codex_cell": (m + control[side, 0, None], 0),
        "midpoint_cell": (m + middle[side, 0, None], 0),
        "one_random": (m + diff[:, :, 0].T, 1),
        "one_disagreement": (m + diff[:, side, 0].T, 1),
        "one_any_criterion": (m + diff.reshape(len(diff), 6)[:, active].T, 1),
        "two_ratings": (m + diff[:, :, 0].sum(1), 2),
    }
    opts["any_second_codex"] = (m + control.ravel()[active, None], 0)
    opts.update({k: (val, 0) for k, val in pair["alternatives"].items()})
    out = {k: measure(s, target, cost) for k, (s, cost) in opts.items()}
    out["two_random_half"] = (out["auto"] + out["two_ratings"]) / 2
    return out


def reference_means(pair):
    # Only one source needed. Every other distinct reviewer on each side
    # contributes to the independent per-clip mean, subject to min. 2 ratings.
    a, b = pair["votes"]
    sides = highest(pair["var"][:, 0])
    m = margin(pair["base"])
    table = defaultdict(list)
    for side in sides:
        votes = pair["votes"][side]
        stats = defaultdict(list)
        for person, scores in votes.items():
            left = [v for k, v in a.items() if k != person]
            right = [v for k, v in b.items() if k != person]
            if min(len(left), len(right)) < 2:
                continue
            truth = margin(np.array([np.mean(left, axis=0), np.mean(right, axis=0)]))
            sign = 1 if side == 0 else -1
            prev = pair["base"][side, 0]
            for name, value in [
                ("auto", m),
                ("single_codex", margin(pair["answers"])),
                ("one_disagreement", m + sign * (scores[0] - prev)),
                ("second_codex_cell", m + sign * (pair["replicate"][side, 0] - prev)),
                ("midpoint_cell", m + sign * (3 - prev)),
                *pair["alternatives"].items(),
            ]:
                stats[name].append(
                    measure(value, truth, int(name == "one_disagreement"))
                )
        if not stats:
            return None
        for k, z in stats.items():
            table[k].append(np.mean(z, axis=0))
    return {k: np.mean(z, axis=0) for k, z in table.items()}


def half(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    for items in by_family.values():
        gap = np.array([abs(row["margin"]) for row in items])
        limit = np.median(gap)
        pick = (gap < limit).astype(float)
        tied = gap == limit
        if tied.any():
            pick[tied] = (len(gap) / 2 - pick.sum()) / tied.sum()
        assert np.isclose(pick.sum(), len(gap) / 2)
        for row, p in zip(items, pick, strict=True):
            stats = row["stats"]
            stats["two_close_half"] = p * stats["two_ratings"] + (1 - p) * stats["auto"]


def collect(pairs, mode):
    out = []
    for pair in pairs:
        stats = (
            reference_means(pair)
            if mode == "reference_means"
            else choices(pair, mode == "four")
        )
        if stats:
            out.append(
                {
                    "family": pair["family"],
                    "group": pair["group"],
                    "prompt": pair["prompt"],
                    "margin": margin(pair["base"]),
                    "stats": stats,
                }
            )
    if mode != "reference_means":
        half(out)
    return out


def report(rows):
    if not rows:
        return {"n": 0}
    # Resample the same setup across families together.
    groups, ix = np.unique([r["group"] for r in rows], return_inverse=True)
    n = len(groups)
    w = (
        np.random.default_rng(50242)
        .multinomial(n, np.full(n, 1 / n), size=5000)[:, ix]
        .astype(float)
    )
    w /= w.sum(1, keepdims=True)
    cols = [
        "agreement",
        "quality_above_random",
        "ratings",
        "retained",
        "retained_agree_sum",
        "right_at_reference_margin",
        "wrong_at_reference_margin",
    ]
    values = {k: np.stack([r["stats"][k] for r in rows]) for k in rows[0]["stats"]}
    arms = {}
    diffs = {}
    for name, x in values.items():
        arms[name] = dict(zip(cols, x.mean(0).tolist(), strict=True))
        z = arms[name]
        z["agreement_retained"] = (
            z.pop("retained_agree_sum") / z["retained"] if z["retained"] else None
        )

    def contrast(first, second):
        gain = values[first][:, :2] - values[second][:, :2]
        means = gain.mean(0)
        lo, hi = np.quantile(w @ gain, [0.025, 0.975], axis=0)
        return {key: [means[i], lo[i], hi[i]] for i, key in enumerate(cols[:2])}

    for arm in values:
        if arm != "one_disagreement":
            diffs[arm] = contrast("one_disagreement", arm)
    secondary = {}
    for extra in ("two_close_half", "one_any_criterion", "two_ratings"):
        if extra in values:
            controls = ["auto", "single_codex", "selected", "stack_all"]
            if extra == "one_any_criterion":
                controls.append("any_second_codex")
            secondary[extra] = {k: contrast(extra, k) for k in controls if k in values}
    return {
        "n": len(rows),
        "setups": n,
        "arms": arms,
        "one_disagreement_minus": diffs,
        "secondary_minus": secondary,
    }


def study(pairs, seen):
    out = {}
    for mode in ("four", "role_disjoint", "reference_means"):
        rows = collect(pairs, mode)
        groups = {"all": rows}
        if seen:
            groups["new_prompt"] = [r for r in rows if r["prompt"] not in seen]
            for family in sorted({r["family"] for r in rows}):
                groups[family] = [r for r in rows if r["family"] == family]
        out[mode] = {k: report(v) for k, v in groups.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", choices=["discovery", "replication"])
    ap.add_argument("--readers-only", action="store_true")
    ap.add_argument("--family", choices=["ltx", "cosmos"])
    ap.add_argument("--baselines", type=Path)
    args = ap.parse_args()
    discovery = cohorts.load("discovery", include_excluded=True)
    seen = set()
    if args.cohort == "replication":
        seen = {r["prompt"] for r in discovery}
        rows = (
            cohorts.load(args.family, machines=())
            if args.readers_only
            else cohorts.load(args.family)
        )
    else:
        rows = discovery
    controls = json.loads(args.baselines.read_text()) if args.baselines else None
    cases = prepare(rows, args.readers_only, controls)
    print(json.dumps(study(cases, seen), indent=2))
