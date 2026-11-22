"""Separate high panel agreement from reproducible human–detector disagreements."""

import json

import numpy as np
from scipy.special import comb

from inputs import load


def run():
    r = load()
    ratings = r["ratings"]
    counts = (ratings[:, :, None] == np.arange(7)).sum(1)
    n = counts.sum(1)
    n_lex = n - counts[:, 6]
    target = r["intended"]
    k = counts[np.arange(len(n)), target]
    whi = r["whi"].argmax(1)
    e = r["empha"][:, :, 0].argmax(1)
    h = r["nwu"].argmax(1)
    fail = (whi != target) & (e != target)
    fail3 = fail & (h != target)
    out = {}
    short = r["seconds"] < 3
    for name, mask in [
        ("short", short),
        ("all", np.ones_like(short)),
        ("under2", r["seconds"] < 2),
    ]:
        clear = mask & (n >= 5) & (k / n >= 0.8)
        q = {
            "count": int(mask.sum()),
            "votes": int(n[mask].sum()),
            "n_ge5": int((mask & (n >= 5)).sum()),
            "human_requested": float(np.mean((k / n)[mask])),
            "human_lexical": float(np.mean((n_lex / n)[mask])),
            "high_consensus": int(clear.sum()),
            "unanimous": int((clear & (k == n)).sum()),
            "clear_missed_both": int((clear & fail).sum()),
            "clear_missed_three": int((clear & fail3).sum()),
        }
        agreement = (counts * (counts - 1)).sum(1) / (n * (n - 1))
        q["distinct_vote_agreement"] = float(agreement[mask].mean())
        q["high_consensus_any_word"] = int(
            (mask & (n >= 5) & (counts[:, :6].max(1) / n >= 0.8)).sum()
        )
        for method, p in [("whi", whi), ("empha", e), ("nwu", h)]:
            q[method] = {
                "matches_command": float((p[mask] == target[mask]).mean()),
                "matches_listener": float(
                    (counts[np.arange(len(n)), p] / n)[mask].mean()
                ),
                "clear_missed": int((clear & (p != target)).sum()),
            }
        for subset, flag in [
            ("any", mask),
            ("two_miss", mask & fail),
            ("three_miss", mask & fail3),
        ]:
            # Screen a fresh clip using three distinct votes. Require all three to
            # name its intended target. Score another response from the remainder.
            use = flag & (n >= 4) & (k >= 3)
            prob = comb(k[use], 3) / comb(n[use], 3)
            rest = (k[use] - 3) / (n[use] - 3)
            q["screen_" + subset] = {
                "possible_clips": int(use.sum()),
                "expected_passes": float(prob.sum()),
                "remaining_recognition": float(np.average(rest, weights=prob))
                if prob.sum() > 0
                else None,
            }
        out[name] = q
    examples = []
    for idx in np.flatnonzero(short & (n >= 5) & (k / n >= 0.8) & fail):
        words = r["sentence"][idx].split()
        examples.append(
            {
                "clip": r["clip"][idx],
                "seconds": float(r["seconds"][idx]),
                "sentence": r["sentence"][idx],
                "intended": words[target[idx]],
                "human": [int(k[idx]), int(n[idx])],
                "whi": words[whi[idx]],
                "empha": words[e[idx]],
                "nwu": words[h[idx]],
            }
        )
    out["cases"] = examples
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
