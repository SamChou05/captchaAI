"""Check disjoint record sampling, prompt holdout and independent calculations."""

import json
import math
from collections import Counter
from itertools import combinations

import numpy as np

from episodes import episodes
from posterior import learn
from priors import crossfit, load


def toy():
    sample = np.repeat(np.arange(5), [3, 3, 3, 3, 3])
    n = len(sample)

    def count(sel):
        return tuple(np.bincount(sample[list(sel)], minlength=5))

    direct = Counter()
    for take in combinations(range(n), 10):
        q = count(take)
        left = sorted(set(range(n)) - set(take))
        for add in combinations(left, 3):
            direct[q, count(add)] += 1
    total = sum(direct.values())
    a, b, true, prob = episodes(np.bincount(sample), 3)
    assert len(prob) == len(direct)
    for s, t, p in zip(a, b, prob):
        assert abs(p - direct[tuple(s), tuple(t)] / total) < 1.0e-12


def agreement(d):
    source = json.load(open("agreement.json"))
    utility = json.load(open("utility.json"))
    for threshold in range(8, 11):
        eligible = human = positive = model = 0
        for n, counts, guess in zip(d["n"], d["counts"], d["z"]["codex_full"]):
            h = counts[3:].sum()
            for s in range(11):
                if max(s, 10 - s) < threshold:
                    continue
                w = math.comb(h, s) * math.comb(n - h, 10 - s) / math.comb(n, 10)
                eligible += w
                positive += w * (s > 5)
                yes = (h - s) / (n - 10)
                human += w * (yes if s > 5 else 1 - yes)
                model += w * ((guess >= 4) == (s > 5))
        dct = source[f"high4_{threshold}of10"]["all"]
        check = [
            dct["expected_items"],
            dct["expected_low_high"][1],
            dct["methods"]["human"]["agreement"][0],
            dct["methods"]["codex_full"]["agreement"][0],
        ]
        np.testing.assert_allclose(
            check,
            [eligible, positive, human / eligible, model / eligible],
            rtol=0,
            atol=1.0e-11,
        )
        for k in ("1", "3"):
            use = utility[k][str(threshold)]
            ret = utility[k][str(threshold) + "_pass"]
            np.testing.assert_allclose(use["expected_clips"], eligible)
            np.testing.assert_allclose(
                ret["expected_clips"] / eligible,
                dct["methods"]["human" if k == "1" else "all3"]["agreement"][0],
            )
        for col in ("auto10/group_rmse", "auto10/brier", "auto/group_rmse"):
            x = [utility[k][str(threshold)]["table"][col] for k in ("1", "3")]
            np.testing.assert_allclose(x[0], x[1], rtol=0, atol=1.0e-12)


def leakage(d):
    prior, global_, states = learn(d, crossfit(d))
    for f in range(5):
        sel = d["folds"] == f
        copy = d.copy()
        for k in ["counts", "freq"]:
            copy[k] = d[k].copy()
            copy[k][sel] = copy[k][sel, ::-1]
        alt, alt_center, alt_state = learn(copy, crossfit(copy))
        np.testing.assert_array_equal(prior[sel], alt[sel])
        np.testing.assert_array_equal(global_[sel], alt_center[sel])
        np.testing.assert_array_equal(states[f], alt_state[f])


if __name__ == "__main__":
    d = load()
    assert d["counts"].sum() == 5436 and d["counts"].shape == (180, 5)
    assert len(set(d["groups"])) == 179
    toy()
    agreement(d)
    leakage(d)
    print(
        "Verified combinatorial draws, exact agreement, common targets and five-fold isolation"
    )
