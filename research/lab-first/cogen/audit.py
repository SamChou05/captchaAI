"""Audit CoGen's archived human clicks against its specialist probabilities."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import load


def stats(rows):
    time = np.array([r["listener_time"] for r in rows])
    valid = (time >= 0) & (time <= 15)
    return {
        "trials": len(rows),
        "people": len({r["listener"] for r in rows}),
        "hits": sum(r["reward"] == 1 for r in rows),
        "median_seconds": float(np.median(time)),
        "time_outside_window": int((~valid).sum()),
        "median_in_range_seconds": float(np.median(time[valid])),
    }


def audit(root):
    rows = load(root)
    report = {"total": len(rows)}
    for i in range(1, 5):
        full = [r for r in rows if r["phase"] == i and r["speaker"] == "full"]
        opening = [r for r in full if r["interaction_round"] == 0]
        new_display = {}
        for r in full:
            key = (r["game"], tuple(sorted(r["listener_context"])))
            if (
                key not in new_display
                or r["interaction_round"] < new_display[key]["interaction_round"]
            ):
                new_display[key] = r
        report[f"round{i}"] = {
            "full": stats(full),
            "first_trial_session": stats(opening),
            "first_for_display": stats(list(new_display.values())),
        }
    report["original_in_round4"] = stats(
        [r for r in rows if r["phase"] == 4 and r["speaker"] == "old_full"]
    )
    p = np.exp([r["listener_logp"] for r in full])
    y = np.array([r["reward"] == 1 for r in full])
    report["r4_specialist"] = {
        "p_gt_half": int((p > 0.5).sum()),
        "human_hits_when_p_le_half": int(y[p <= 0.5].sum()),
        "missed_by_humans_when_p_gt_half": int((~y[p > 0.5]).sum()),
        "mean_p": float(p.mean()),
    }
    assert all(r["selection"] in r["listener_context"] for r in full)
    assert all(r["gt_target"] in r["similarity_block"] for r in full)
    errors = [r for r in full if r["reward"] != 1]
    inside = [r for r in errors if r["selection"] in r["similarity_block"]]
    random_fill = sum(
        (4 - len(r["similarity_block"])) / (10 - len(r["similarity_block"]))
        for r in errors
        if r["selection"] not in r["similarity_block"]
    )
    report["r4_shortening"] = {
        "ten_option_errors": len(errors),
        "same_cluster": len(inside),
        "expected_still_visible_errors": len(inside) + random_fill,
        "fixed_preference_ceiling": 1 - (len(inside) + random_fill) / len(full),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(audit(parser.parse_args().data), indent=2))
