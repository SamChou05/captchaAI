"""Summarize prescreen agreement, panel-size sensitivity and incremental vote value."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import draw_boot

from consensus import PRIMARY, SCREENS, automated, overall, screens, stats

BOOT = 5000


def brief(result):
    if result["expected_accepted"] == 0:
        return result
    return {
        k: result[k]
        for k in (
            "eligible",
            "expected_accepted",
            "eligible_coverage",
            "expected_by_key",
        )
    } | {
        "human": result["human"]["match"],
        "visual": result["models"]["visual"],
        "specialist": result["models"]["specialist"],
    }


def main():
    root = Path(__file__).resolve().parents[1]
    data = dict(np.load(root / "dataset.npz"))
    counts = data["counts"]
    assert counts.shape == (180, 3) and int(counts.sum()) == 3420
    size = counts.sum(1)
    assert set(data["names"]) >= {"codex_full_normal", "qwen_full_normal", "log_speed"}
    bands = {
        "n5_10": size <= 10,
        "n11_20": (size >= 11) & (size <= 20),
        "n21_29": (size >= 21) & (size < 30),
        "n30_plus": size >= 30,
    }
    phys = dict(np.load(root.parent / "dataset.npz"))
    assert np.array_equal(phys["ids"], data["ids"])
    pc = phys["counts"]
    physical = np.column_stack([pc[:, :2].sum(1), pc[:, 2], pc[:, 3:].sum(1)])
    result = {
        "overall": overall(counts),
        "physics_collapsed": overall(physical),
        "bands": {name: overall(counts[take]) for name, take in bands.items()},
        "bootstrap": BOOT,
        "features": data["names"].tolist(),
        "screens": {},
        "sensitivity": {},
    }
    calls = automated(data)
    boot = draw_boot(data, BOOT)
    for k, thresholds in SCREENS.items():
        h, prob, remaining = screens(counts, k)
        for t in thresholds:
            detail = (k, t) in PRIMARY
            label = f"{t}_of_{k}"
            weights = prob * (h.max(1) >= t)
            eligible = size > k
            result["screens"][label] = stats(
                data, counts, eligible, h, weights, remaining, calls, boot, detail
            )
            if detail:
                result["sensitivity"][label] = {
                    name: brief(
                        stats(
                            data,
                            counts,
                            eligible & take,
                            h,
                            weights,
                            remaining,
                            calls,
                            boot,
                            False,
                        )
                    )
                    for name, take in {**bands, "common_12_plus": size >= 12}.items()
                }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
