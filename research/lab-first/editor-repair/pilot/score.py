"""Decode the two weak rankings and score repair policies against unchanged."""

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from packet import ARMS, LETTERS, SEEDS, assignment

PAIRS = [
    ("human", "input"),
    ("pal", "input"),
    ("qwen", "input"),
    ("human", "pal"),
    ("human", "qwen"),
    ("pal", "qwen"),
]
MENUS = {
    "auto": ["input", "pal", "qwen"],
    "replace": ["input", "pal", "human"],
    "expand": ["input", "pal", "qwen", "human"],
}


def decode(key, lines):
    by_id = {}
    positions = []
    assert len(lines) == len(key) == 58
    for (number, entry), line in zip(key.items(), lines, strict=True):
        num, order = line.strip().split()
        assert num == number and re.fullmatch("[ABCD]([>=][ABCD]){3}", order)
        assert sorted(re.findall("[ABCD]", order)) == list(LETTERS)
        pos = np.zeros(4, dtype=int)
        for j, tie in enumerate(order.split(">")):
            for letter in tie.split("="):
                pos[LETTERS.index(letter)] = j
        positions.append(pos)
        by_id[entry["id"]] = [pos[entry["order"].index(name)] for name in ARMS]
    return np.array([by_id[uid] for uid in sorted(by_id)]), np.array(positions)


def top_fractions(rank, names):
    top = rank == 0
    votes = top / top.sum(axis=-1, keepdims=True)
    return dict(
        zip(names, votes.reshape(-1, len(names)).mean(axis=0).tolist(), strict=True)
    )


def read(packet):
    with gzip.open(HERE.parent / "cotargets.jsonl.gz", "rt") as f:
        ids = sorted(v["id"] for v in map(json.loads, f))
    assert len(ids) == len(set(ids)) == 58
    ranks = []
    summary = []
    for reader, seed in enumerate(SEEDS, 1):
        key = assignment(ids, seed)
        if packet:
            assert json.loads((packet / f"key{reader}.json").read_text()) == key
            file = packet / f"reader{reader}" / "rankings.txt"
        else:
            file = HERE / f"reader{reader}.txt"
        rank, pos = decode(key, file.read_text().splitlines())
        ranks.append(rank)
        summary.append(
            {
                "top_share_by_letter": top_fractions(pos, LETTERS),
                "top_share_by_arm": top_fractions(rank, ARMS),
                "any_top_tie": int(((rank == 0).sum(1) > 1).sum()),
                "all_four_tied": int((rank.max(axis=1) == 0).sum()),
            }
        )
    return ids, np.stack(ranks), summary


def counts(sign):
    return {
        "win": int((sign == 1).sum()),
        "tie": int((sign == 0).sum()),
        "loss": int((sign == -1).sum()),
    }


def interval(sign):
    by_case = sign.mean(0)
    indices = np.random.default_rng(312).integers(
        len(by_case), size=(10000, len(by_case))
    )
    return np.quantile(by_case[indices].mean(1), [0.025, 0.975]).tolist()


def compare(diff):
    # diff is positive for a win, negative for a loss, and zero for a tie.
    sign = np.sign(diff)
    return {
        "reader1": counts(sign[0]),
        "reader2": counts(sign[1]),
        "pooled": counts(sign),
        "net_win": float(sign.mean()),
        "net_ci": interval(sign),
        "both_win": int((sign == 1).all(0).sum()),
        "both_loss": int((sign == -1).all(0).sum()),
        "same_relation": int((sign[0] == sign[1]).sum()),
        "opposing_strict": int((sign.prod(0) == -1).sum()),
    }


def menu_test(ranks):
    # Evaluate a selection from one reader in the independently shuffled other reading.
    grades = {}
    choices = {}
    for label, menu in MENUS.items():
        options = np.array([ARMS.index(v) for v in menu])
        winner = options[ranks[:, :, options].argmin(-1)]
        choices[label] = winner
        grades[label] = np.take_along_axis(ranks[::-1], winner[..., None], axis=2)[
            ..., 0
        ]
    results = {}
    for label in MENUS:
        diff = ranks[::-1, :, 0] - grades[label]
        results[label] = {
            "vs_unchanged": compare(diff),
            "selection_counts": {
                k: int((choices[label] == i).sum()) for i, k in enumerate(ARMS)
            },
        }
        if label != "auto":
            results[label]["vs_auto"] = compare(grades["auto"] - grades[label])
            results[label]["changed_choices"] = int(
                (choices[label] != choices["auto"]).sum()
            )
    return results


def independent(ids):
    values = json.loads((HERE / "isolated.json").read_text())
    assert set(values) == set(ids)
    distances = np.array([values[uid]["rgb_distance"] for uid in ids])
    result = {
        "unchanged_unique_rgb_medoid": int(
            (distances[:, 0] < distances[:, 1:].min(1)).sum()
        )
    }
    for metric in ("musiq", "topiq_nr"):
        scores = np.array([values[uid][metric] for uid in ids])
        assert scores.shape == (58, 4) and np.isfinite(scores).all()
        item = {}
        for a, b in PAIRS:
            delta = scores[:, ARMS.index(a)] - scores[:, ARMS.index(b)]
            item[f"{a}_vs_{b}"] = {
                **counts(np.sign(delta)),
                "mean": float(delta.mean()),
                "ci": interval(delta[None]),
            }
        result[metric] = item
    return result


def main(packet):
    ids, ranks, readers = read(packet)
    outcomes = {
        a + "_vs_" + b: compare(ranks[:, :, ARMS.index(b)] - ranks[:, :, ARMS.index(a)])
        for a, b in PAIRS
    }
    best = ranks == 0
    agreement = {
        "same_ranking": int((ranks[0] == ranks[1]).all(-1).sum()),
        "same_top_set": int((best[0] == best[1]).all(-1).sum()),
        "top_overlap": int((best[0] & best[1]).any(-1).sum()),
    }
    # Count images where both readers rank the click above every automatic alternative.
    only_click = best[:, :, 1] & (best.sum(-1) == 1)
    useful = [uid for uid, good in zip(ids, only_click.all(0), strict=True) if good]
    return {
        "n": len(ids),
        "reader_summaries": readers,
        "pooled_top_share": top_fractions(ranks, ARMS),
        "pairwise": outcomes,
        "agreement": agreement,
        "human_sole_best_both_ids": useful,
        "menu": menu_test(ranks),
        "isolated": independent(ids),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path, nargs="?")
    print(json.dumps(main(parser.parse_args().packet), indent=2))
