"""Evaluate a blind choice of the clearer clip and a command-informed choice."""

import argparse
import json
from pathlib import Path

import numpy as np

from design import CODES, paired_key, table
from score import (
    ARCHIVE,
    COLLAPSE,
    clip_scores,
    matched_checks,
    preference,
    uncertainty,
)


def collect(layout, folder):
    responses = []
    arms = []
    for reader in ("reader1", "reader2"):
        answers = {}
        for line in (folder / reader / "answers.txt").read_text().splitlines():
            if not line.strip():
                continue
            qid, *judgment = line.split()
            assert qid not in answers
            answers[qid] = judgment
        arms.append(answers)
    for r in layout:
        blind, action = arms[0].pop(r["qid"])
        (informed,) = arms[1].pop(r["qid"])
        responses.append({**r, "blind": blind, "action": action, "informed": informed})
    assert not any(arms)
    return responses


def validate(rows, responses):
    for r, v in zip(rows, responses, strict=True):
        assert all(v[k] == val for k, val in r.items())
        assert v["blind"] in {"A", "B", "T"} and v["informed"] in {"A", "B", "T"}
        assert v["action"] in set(CODES.values()) | {"u"}
        assert v["blind"] != "T" or v["action"] == "u"


def score(source, responses):
    bench = table(source, "bench")
    prefix = {}
    for r in map(json.loads, ARCHIVE.read_text().splitlines()):
        if r["cohort"] == "matched":
            cmd = CODES[bench[r["pair_id"]]["actions"][0]]
            prefix[r["pair_id"], r["side"]] = clip_scores(r, cmd)
    # Use the same scene order for bootstrap as score.py.
    responses = sorted(responses, key=lambda x: x["pair_id"])
    records = [bench[v["pair_id"]] for v in responses]
    actual = [CODES[r["actions"][0]] for r in records]
    motion = [r["action"] for r in responses]
    picked = np.array([v["blind"] != "T" for v in responses])
    labeled = np.array([m != "u" for m in motion])
    exact = np.equal(actual, motion)
    coarse = np.equal(
        [COLLAPSE.get(x, x) for x in actual], [COLLAPSE.get(x, x) for x in motion]
    )
    units = np.array([r["block"] for r in responses])
    strata = np.zeros(len(units))
    gold = np.array(
        [
            1 if r["A"] == b["label"]["action"] else -1
            for r, b in zip(responses, records)
        ]
    )
    assert len(gold) == 54 and gold.sum() == 0
    preds = {
        arm: np.array([{"A": 1, "B": -1, "T": 0}[r[arm]] for r in responses])
        for arm in ("blind", "informed")
    }
    a = [prefix[r["pair_id"], r["A"]] for r in responses]
    b = [prefix[r["pair_id"], r["B"]] for r in responses]
    for k in ("command", "top", "top_with_confidence", "peak", "amount"):
        preds[k] = np.sign([x[k] - y[k] for x, y in zip(a, b)])
    correct = preds["blind"] == gold
    both = np.array([x["top"] == y["top"] == 1 for x, y in zip(a, b)])

    def subset(mask):
        result = {}
        if mask.any():
            result = {
                k: preference(v[mask], gold[mask], units[mask], strata[mask])
                for k, v in preds.items()
            }
        return result

    rates = {
        "chose_clip": picked,
        "chose_and_named": labeled,
        "named_exact": exact,
        "named_coarse": coarse,
        "preferred_and_named_exact": correct & exact,
        "preferred_and_named_coarse": correct & coarse,
        "agreement_between_arms": preds["blind"] == preds["informed"],
    }
    return {
        "preferences": subset(np.ones(len(units), bool)),
        "rates": {
            name: {"count": int(v.sum()), **uncertainty(v, units, strata)}
            for name, v in rates.items()
        },
        "conditional": {
            "picked_clip": subset(picked),
            "picked_and_named": subset(labeled),
            "exact_action": subset(exact),
            "coarse_direction": subset(coarse),
            "separate_both_correct": subset(both),
        },
        "matched_checks": {
            k: matched_checks(records, gold, units, strata, preds[k])
            for k in ("blind", "informed")
        },
        "blind_minus": {
            k: uncertainty((preds["blind"] - v) * gold / 2, units, strata)
            for k, v in preds.items()
            if k != "blind"
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    layout = paired_key(args.source)
    if args.packets:
        responses = collect(layout, args.packets)
    else:
        responses = [
            json.loads(x)
            for x in Path(__file__)
            .with_name("paired_responses.jsonl")
            .read_text()
            .splitlines()
        ]
    validate(layout, responses)
    if args.save:
        args.save.write_text("".join(json.dumps(r) + "\n" for r in responses))
    print(json.dumps(score(args.source, responses), indent=2))
