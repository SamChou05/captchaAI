"""Summarize duration errors with session-cluster uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np

LAYOUTS = ["german", "azerty", "spanish", "dvorak", "clearflow"]


def pack():
    raw = {}
    for mode in ("timing", "session", "canvas"):
        for l in LAYOUTS:
            name = f"{l}_{mode}"
            path = Path("durations") / (name + ".npz")
            if not path.exists():
                continue
            d = np.load(path)
            info = json.loads(str(d["meta"]))
            sizes = np.bincount(d["groups"])
            totals = {}
            for k in d:
                if k in ("meta", "groups", "other", "short"):
                    continue
                accum = np.zeros((len(sizes), 2))
                np.add.at(accum, d["groups"], d[k])
                totals[k] = accum.tolist()
            raw[name] = {"meta": info, "sizes": sizes.tolist(), "totals": totals}
    np.savez_compressed("time_groups.npz", payload=json.dumps(raw))


def analyze():
    blocks = json.loads(str(np.load("time_groups.npz")["payload"]))
    report = {}
    for name, row in blocks.items():
        sizes = np.array(row["sizes"])
        n = len(sizes)
        sample = np.random.default_rng(45881).multinomial(
            n, np.full(n, 1 / n), size=5000
        )
        denom = sample @ sizes
        values = {}
        boots = {}
        for k, t in row["totals"].items():
            t = np.array(t)
            avg = t.sum(axis=0) / sizes.sum()
            values[k] = {
                "mae_ms": float(avg[0]),
                "mean_abs_log": float(avg[1]),
                "session_macro_ms": float(np.mean(t[:, 0] / sizes)),
            }
            boots[k] = sample @ t[:, 0] / denom
        ci = {}
        for k in (
            "eight_first",
            "eight_accepted",
            "english_ridge",
            "english_offset",
            "human_ridge",
            "human_median",
            "pooled_ridge",
            "offset64",
            "length",
        ):
            if k not in values:
                continue
            for prior in ("english", "pooled", "generic_shift", "kasroz_shift"):
                if prior not in values:
                    continue
                ci[k + " vs " + prior] = np.quantile(
                    boots[k] - boots[prior], [0.025, 0.975]
                ).tolist()
        report[name] = {"data": row["meta"], "errors": values, "ci_ms": ci}
    return report


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
    print(json.dumps(analyze(), indent=2))
