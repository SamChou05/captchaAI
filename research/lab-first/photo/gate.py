"""Audit the consequences of a peer-consensus gate on first preference votes."""

import json
from pathlib import Path

import numpy as np

from episodes import others
from panel_data import source


def main():
    d, panel, ordinary, _ = source()
    totals, yes = others(d)
    ids = d["pair"][:, 0]
    y = d["label"][:, 0]
    # Peers each contribute at most one decisive vote per image comparison.
    n = totals[ids] - 1
    q = (yes[ids] - y) / np.maximum(n, 1)
    confidence = np.maximum(q, 1 - q)
    can = (ids >= 0) & (y >= 0) & (n >= 10) & (q != 0.5)
    majority = (q > 0.5) == y

    def stats(sel):
        return dict(
            n=int(sel.sum()),
            mean_consistency=float(d["consistency"][sel].mean()) if sel.any() else None,
            passes_retest=int(np.sum(d["consistency"][sel] >= 0.7)),
        )

    output = {}
    for name, sub in [
        ("ordinary", ordinary),
        ("panel", panel),
        ("both", np.r_[ordinary, panel]),
    ]:
        mask = np.isin(np.arange(len(y)), sub)
        result = {
            "initial": len(sub),
            "decisive": int(np.sum(mask & (y >= 0))),
            "peers10_no_tie": int(np.sum(can & mask)),
        }
        for cutoff in [0.5, 0.7, 0.8, 0.9]:
            good = mask & can & (confidence >= cutoff)
            result[str(cutoff)] = {
                "agrees": stats(good & majority),
                "differs": stats(good & ~majority),
            }
        output[name] = result
    Path("results/gate.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output["both"])


if __name__ == "__main__":
    main()
