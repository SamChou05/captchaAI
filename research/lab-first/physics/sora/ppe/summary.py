"""Compare the reduced input and original-reference runs with full 64-frame MLX scores."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr


def read(path, frames):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines()]
    assert len({x["id"] for x in rows}) == len(rows)
    for row in rows:
        assert row.get("sampled_frames", 64) == frames
        assert row["frames"] >= frames
        assert np.isfinite(row["bad_logit"])
        assert np.isclose(row["plausibility_score"], expit(-row["bad_logit"]))
    return {r["id"]: r for r in rows}


def describe(data):
    return {
        "n": len(data),
        "unique_hashes": len({r["sha256"] for r in data.values()}),
        "overlap": sum(r["training_overlap"] for r in data.values()),
        "accepted": sum(r["accepted"] for r in data.values()),
        "bad_logit_quartiles": np.quantile(
            [r["bad_logit"] for r in data.values()], [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
    }


def compare(full, other):
    ids = sorted(full.keys() & other.keys())
    assert all(full[s]["sha256"] == other[s]["sha256"] for s in ids)
    a = np.array([full[s]["bad_logit"] for s in ids])
    b = np.array([other[s]["bad_logit"] for s in ids])
    stats = {
        "n": len(ids),
        "same_decision": sum(full[k]["accepted"] == other[k]["accepted"] for k in ids),
        "bad_logit_mean_abs_difference": float(abs(a - b).mean()),
        "score_mean_abs_difference": float(abs(expit(a) - expit(b)).mean()),
    }
    if len(ids) > 1:
        stats["rank_correlation"] = float(spearmanr(a, b).statistic)
    return stats


def main():
    full = read("predictions.jsonl", 64)
    short = read("short.jsonl", 16)
    cpu = read("cpu.jsonl", 64)
    metrics = {
        "full": describe(full),
        "short": describe(short),
        "short_comparison": compare(full, short),
        "cpu_comparison": compare(full, cpu),
        "four_frame_parity": json.loads(Path("reduced_validation.json").read_text()),
    }
    Path("summary.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
