"""Post hoc reassignments of complete content groups, keeping algorithms fixed."""

from pathlib import Path

import numpy as np

from data import load, reader
from extensions import ordered
from model import joint
from run import prob, save
from triage import branches, sample


def main():
    d = load(True)
    ids = d["sample"][d["starts"]]
    d["blind"] = (d["blind"] + reader(ids, Path("informed.csv"))) / 2
    gt, top = d["defect"], d["top"]
    names, index = np.unique(d["group"], return_inverse=True)
    results = []
    for seed in range(1224, 1236):
        hold = np.random.default_rng(seed).permutation(len(names)) % 4
        d["fold"] = fold = hold[index]
        p = joint(d, True)[0]["stack"]
        base, yes, no, value = branches(p)
        post = prob(p, top) > 0.5
        ask, _ = sample(fold, value, 32)
        focused = np.where(ask, post, base)
        audit, _ = sample(fold, np.where(base, 0, p[:, 1]), 32)
        veto = base | (audit & top)
        same = base.copy()
        for f in range(4):
            n = np.sum(veto & ~base & (fold == f))
            same[ordered(1 - p[:, 0], ~base & (fold == f), n)] = True
        results.append(
            dict(
                seed=seed,
                correct=int((gt == base).sum()),
                full=int((gt == post).sum()),
                focus32=int((gt == focused).sum()),
                release_count=int((~base).sum()),
                missed=int((~base & gt).sum()),
                caught=int((audit & top).sum()),
                matched_caught=int((~base & same & gt).sum()),
                selected_informed_by_both=int((audit & (d["blind"] > 0.5) & top).sum()),
            )
        )
    save("results/stability.json", results)


if __name__ == "__main__":
    main()
