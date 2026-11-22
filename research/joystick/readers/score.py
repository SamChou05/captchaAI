"""Score the archived visual judgments or collect and score new reader responses."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from design import CODES, SIDES, design, order, table

ARCHIVE = Path(__file__).with_name("responses.jsonl")
COLLAPSE = {"sl": "l", "sr": "r", "yl": "l", "yr": "r"}
SIGN = {"left": 1, "right": -1, "tie": 0}
B = 10000
STAGES = ("matched", "middle", "late")


def collect(key, packets):
    answers = {}
    for cohort, reader in sorted({(r["cohort"], r["reader"]) for r in key}):
        path = packets / cohort / f"reader{reader}" / "answers.txt"
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            qid, amount, *tokens = line.split()
            weights = {}
            for token in tokens:
                code, value = token.split("=")
                assert code not in weights
                weights[code] = int(value)
            index = (cohort, reader, qid)
            assert index not in answers
            answers[index] = {"amount": int(amount), "weights": weights}
    rows = [{**r, **answers.pop((r["cohort"], r["reader"], r["qid"]))} for r in key]
    assert not answers
    return rows


def validate(key, responses):
    for k, r in zip(key, responses, strict=True):
        assert all(r[name] == value for name, value in k.items()), r
        p = r["weights"]
        assert set(p) <= set(CODES.values()) | {"s", "o", "u"}
        assert (
            all(isinstance(v, int) and v >= 0 for v in p.values())
            and sum(p.values()) == 100
        )
        assert r["amount"] in range(5)


def top_credit(p, cmd):
    # Random tie breaking if multiple categories have the same highest score.
    peak = max(p.values())
    return (p.get(cmd, 0) == peak) / sum(v == peak for v in p.values())


def clip_scores(row, cmd):
    p = row["weights"]
    coarse_cmd = COLLAPSE.get(cmd, cmd)
    coarse_p = Counter()
    for action, weight in p.items():
        coarse_p[COLLAPSE.get(action, action)] += weight
    intended = p.get(cmd, 0)
    top = top_credit(p, cmd)
    return {
        "command": intended,
        "direction": coarse_p[coarse_cmd],
        "amount": row["amount"],
        "top": top,
        "three_level": (int(intended >= 25) + int(intended >= 75)) / 2,
        "top_with_confidence": top * (1 if intended >= 75 else 0.5),
        "top_direction": top_credit(coarse_p, coarse_cmd),
        "peak": max(p.get(c, 0) for c in CODES.values()),
    }


def generator_pair(row):
    a, b = (row[side]["model"] for side in SIDES)
    return (tuple(sorted((a, b))), 1 if a < b else -1)


def conditional_shuffle(pred, gold, keys):
    # A model pair with shared generators may be biased toward one source.
    # Shuffle human verdicts only among pairs with the exact same generators.
    groups = defaultdict(list)
    pos = np.array([sign for _, sign in keys])
    pred = np.sign(pred) * pos
    gold = gold * pos
    for i, (models, _) in enumerate(keys):
        if gold[i]:
            groups[models].append(i)
    rng = np.random.default_rng(114932)
    null = np.zeros(B)
    varying = 0
    for idx in groups.values():
        sample = gold[idx]
        if len(set(sample)) > 1 and len(set(pred[idx])) > 1:
            varying += len(idx)
        perm = rng.permuted(np.tile(sample, (B, 1)), axis=1)
        null += perm @ pred[idx]
    actual = pred @ gold
    return {
        "expected_accuracy": float((1 + np.mean(null) / np.count_nonzero(gold)) / 2),
        "p_one_sided": float((np.sum(null >= actual) + 1) / (B + 1)),
        "varying": varying,
    }


def uncertainty(values, units, strata):
    """Resample whole units within strata, retaining their original observation weights."""
    rng = np.random.default_rng(8920121)
    entries = []
    draws = []
    for s in np.unique(strata):
        ids = np.unique(units[strata == s])
        draws.append(
            rng.integers(len(entries), len(entries) + len(ids), size=(B, len(ids)))
        )
        for uid in ids:
            v = values[units == uid]
            entries.append((v.sum(), len(v)))
    sampled = np.column_stack(draws)
    sums, counts = np.array(entries).T
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {
        "mean": float(np.mean(values)),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def preference(sc, gold, units, strata):
    pred = np.sign(sc)
    decided = gold != 0
    prod = (pred * gold)[decided]
    return {
        "strict_three_way_correct": int((pred == gold).sum()),
        "n": len(gold),
        "correct": int((prod > 0).sum()),
        "incorrect": int((prod < 0).sum()),
        "tied_scores": int((prod == 0).sum()),
        **uncertainty((1 + prod) / 2, units[decided], strata[decided]),
    }


def generator_prior(test_ids, groups, bench):
    excluded = {groups[pid] for pid in test_ids}
    training = [r for pid, r in bench.items() if groups[pid] not in excluded]
    votes = Counter()
    for r in training:
        models, sign = generator_pair(r)
        votes[models] += sign * SIGN[r["label"]["action"]]
    test_pairs = [generator_pair(bench[pid]) for pid in test_ids]
    return np.array([votes[p] * sign for p, sign in test_pairs]), len(training)


def matched_checks(records, gold, units, strata, delta):
    masks = {
        "same_full": np.zeros(len(units), bool),
        "same_order": np.zeros(len(units), bool),
        "same_family": np.zeros(len(units), bool),
    }
    margins = []
    for unit in np.unique(units):
        i, j = np.flatnonzero(units == unit)
        a, b = records[i], records[j]
        masks["same_full"][[i, j]] = a["actions"] == b["actions"]
        masks["same_order"][[i, j]] = order(a) == order(b)
        masks["same_family"][[i, j]] = a["trajectory_family"] == b["trajectory_family"]
        # Opposite winners make this the differential advantage across scenes after orienting to the same generator.
        margins.append(delta[i] * gold[i] + delta[j] * gold[j])
    values = {
        k: preference(delta[mask], gold[mask], units[mask], strata[mask])
        for k, mask in masks.items()
    }
    n = len(margins)
    values["two_scene_ordering"] = preference(
        margins, np.ones(n), np.arange(n), np.zeros(n)
    )
    return values


def score(cohort, responses, bench, groups):
    cohorts = STAGES if cohort == "three" else (cohort,)
    scores = defaultdict(list)
    blocks = {}
    commands = {}
    for r in responses:
        if r["cohort"] in cohorts:
            pid = r["pair_id"]
            cmd = CODES[bench[pid]["actions"][r["start"] // 8]]
            scores[pid, r["side"]].append(clip_scores(r, cmd))
            blocks[pid] = r["block"]
            commands[pid] = cmd
    assert all(len(r) == len(cohorts) for r in scores.values())
    ids = sorted(blocks)
    records = [bench[pid] for pid in ids]
    cmds = np.array([commands[pid] for pid in ids])
    gold = np.array([SIGN[row["label"]["action"]] for row in records])
    if cohort != "balanced":
        units = np.array([blocks[pid] for pid in ids])
        strata = np.zeros(len(ids))
    else:
        units = np.arange(len(ids))
        strata = cmds

    metrics = {
        k: np.array(
            [[np.mean([v[k] for v in scores[p, s]]) for s in SIDES] for p in ids]
        )
        for k in scores[ids[0], "left"][0]
    }
    diffs = {k: v[:, 0] - v[:, 1] for k, v in metrics.items()}
    diffs["generator_prior"], train_n = generator_prior(ids, groups, bench)
    delta = diffs["command"]
    result = {
        "generator_prior_training_n": train_n,
        "clip_scores": {
            k: uncertainty(v.mean(axis=1), units, strata) for k, v in metrics.items()
        },
        "preference": {k: preference(v, gold, units, strata) for k, v in diffs.items()},
        "other_axes": {},
        "winner_loser": {},
        "per_command": {},
        "paired_accuracy_gap": {},
    }
    for axis in ("appearance", "motion"):
        target = np.array([SIGN[row["label"][axis]] for row in records])
        result["other_axes"][axis] = preference(delta, target, units, strata)
    decided = gold != 0
    for k, v in metrics.items():
        left, right = v[decided].T
        favor = gold[decided] > 0
        result["winner_loser"][k] = [
            float(np.where(favor, left, right).mean()),
            float(np.where(favor, right, left).mean()),
        ]
    for name, sc in diffs.items():
        gap = (np.sign(delta) - np.sign(sc)) * gold / 2
        result["paired_accuracy_gap"][name] = uncertainty(
            gap[decided], units[decided], strata[decided]
        )
    if cohort != "three":
        for cmd in np.unique(cmds):
            result["per_command"][cmd] = {
                "n": int((cmds == cmd).sum()),
                **{k: float(v[cmds == cmd].mean()) for k, v in metrics.items()},
            }
        horizontal = np.isin(cmds, tuple(COLLAPSE))
        result["horizontal"] = {
            k: uncertainty(
                metrics[k][horizontal].mean(axis=1),
                units[horizontal],
                strata[horizontal],
            )
            for k in ("top", "top_direction")
        }
    both = np.all(metrics["top"] == 1, axis=1)
    if (both & decided).any():
        result["both_top_correct"] = preference(
            delta[both], gold[both], units[both], strata[both]
        )
    if cohort != "balanced":
        result["matched_checks"] = matched_checks(records, gold, units, strata, delta)
        result["categorical_matched_checks"] = matched_checks(
            records, gold, units, strata, diffs["top"]
        )
    else:
        result["conditional_shuffle"] = conditional_shuffle(
            delta, gold, [generator_pair(r) for r in records]
        )
    return result, {k: (np.sign(v) * gold + 1) / 2 for k, v in diffs.items()}, units


def contrasts(credit, units):
    three = credit["three"]
    prefix = credit["matched"]
    random_time = np.mean([credit[s]["top"] for s in STAGES], axis=0)
    diffs = {
        "three_categorical_minus_first_categorical": three["top"] - prefix["top"],
        "three_categorical_minus_random_time_categorical": three["top"] - random_time,
        "three_categorical_minus_first_soft": three["top"] - prefix["command"],
        "three_soft_minus_first_soft": three["command"] - prefix["command"],
        "first_top_with_confidence_minus_first_categorical": prefix[
            "top_with_confidence"
        ]
        - prefix["top"],
        "three_top_with_confidence_minus_three_categorical": three[
            "top_with_confidence"
        ]
        - three["top"],
    }
    return {
        k: uncertainty(gap, units, np.zeros(len(units))) for k, gap in diffs.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--packets", type=Path, help="Read answers.txt in each generated packet"
    )
    parser.add_argument(
        "--save", type=Path, help="Export the validated judgments as JSON Lines"
    )
    args = parser.parse_args()
    key = design(args.source)
    if args.packets:
        responses = collect(key, args.packets)
    else:
        responses = [json.loads(line) for line in ARCHIVE.read_text().splitlines()]
    validate(key, responses)
    if args.save:
        args.save.write_text("".join(json.dumps(r) + "\n" for r in responses))
    bench = table(args.source, "bench")
    groups = {
        pid: r["group_id"] for pid, r in table(args.source, "scene_groups").items()
    }
    result, credit = {}, {}
    for cohort in ("balanced", *STAGES, "three"):
        result[cohort], credit[cohort], units = score(cohort, responses, bench, groups)
    result["temporal_gaps"] = contrasts(credit, units)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
