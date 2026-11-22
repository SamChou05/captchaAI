"""Independent rational scores, eligibility funnel and holdout calculations."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np

from data import load, read
from panels import hist


def independently():
    array = load()["table"]
    users = defaultdict(dict)
    for p, m, u, *scores in array.tolist():
        if min(scores) > 0:
            users[p, m][u] = scores

    def ave(m, axis=None):
        count = len(m)
        total = sum(sum(v) - (v[axis] if axis is not None else 0) for v in m.values())
        return Fraction(total, count)

    clips = defaultdict(list)
    for (p, m), v in users.items():
        clips[p].append(v)
    counts = Counter()
    drops = [Counter() for _ in range(3)]
    review_hits = 0
    review_count = 0
    for vs in clips.values():
        for x, y in combinations(vs, 2):
            same = set(x) & set(y)
            delta = ave(x) - ave(y)
            enough = min(len(x), len(y)) >= 2
            good = abs(delta) >= 1 and enough
            ans = (
                "ties"
                if delta == 0
                else "low"
                if abs(delta) < 1
                else "raters"
                if not enough
                else "accepted"
            )
            counts[ans] += len(same)
            for j in range(3):
                d = ave(x, j) - ave(y, j)
                ok = enough and abs(d) >= Fraction(2, 3)
                f = drops[j]
                if good and not ok:
                    f["lost"] += len(same)
                if ok and not good:
                    f["added"] += len(same)
                if good and ok and d * delta < 0:
                    f["admitted_reversed"] += len(same)
            if min(len(x), len(y)) < 3:
                continue
            for u in same:
                target = sum(x[u]) - sum(y[u])
                a = [sum(v) for k, v in x.items() if k != u]
                b = [sum(v) for k, v in y.items() if k != u]
                gap = np.array(
                    [
                        i + j - k - l
                        for i, j in combinations(a, 2)
                        for k, l in combinations(b, 2)
                    ]
                )
                review_count += (abs(gap) >= 2).mean()
                review_hits += np.mean(
                    (abs(gap) >= 2) * (0.5 + 0.5 * np.sign(gap * target))
                )
    f = read("funnel.json")
    for k, v in counts.items():
        assert f["pools"]["display"][k] == v
    for j, k in enumerate(["SA", "PTV", "persistence"]):
        case = f["drop"]["display"]["scaled"]["axes"][k]
        for name, num in drops[j].items():
            assert num == case[name]
    expected = read("heldout.json")["2"]["methods"]["2@1"]["agreement"][0]
    assert abs(review_hits / review_count - expected) < 1.0e-12
    assert (
        abs(
            read("equal_yield.json")["1"]["methods"]["three_axes"]["accuracy"][0]
            - expected
        )
        < 1.0e-12
    )


def panel_check():
    a = {1: (1, 3, 5), 2: (1, 1, 1), 3: (2, 3, 4), 4: (3, 3, 5), 5: (5, 5, 5)}
    b = {2: (1, 1, 2), 3: (3, 3, 3), 4: (3, 3, 3), 5: (3, 3, 3), 6: (5, 5, 1)}
    groups = []
    for left in combinations(a, 2):
        for right in combinations(b, 2):
            diff = sum(sum(a[i]) for i in left) - sum(sum(b[i]) for i in right)
            groups.append((diff, set(left + right)))
    direct = Counter((x, y) for x, p in groups for y, q in groups if not p & q)
    mass, range_ = hist(a, b, 2, False)
    assert len(np.nonzero(mass)[0]) == len(direct)
    for (x, y), w in direct.items():
        assert mass[x + 24, y + 24] == w / sum(direct.values())


if __name__ == "__main__":
    independently()
    panel_check()
    print(
        "Verified funnel, criterion ablations, held-out co-rater agreement and disjoint panels"
    )
