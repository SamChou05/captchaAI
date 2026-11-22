"""Real complete-set clicks and an expected uniformly sampled audit anchor."""

import json
from collections import defaultdict

import numpy as np

from penguins import WORK, assign, points
from replay import replay


def metric(rows, scale):
    # Image and annotator observations remain clustered by camera.
    by_site = defaultdict(lambda: np.zeros(9))
    for row in rows:
        ref = points(row["ref"])
        k = len(ref)
        totals = by_site[row["site"]]
        for observer in row["observers"]:
            totals[0] += 1
            m = len(assign(observer, ref, scale * row["rad"])[1])
            if len(observer) != k:
                continue
            exact = m == k
            # Test the anchor using only its own coordinate. Remove the
            # nearest click, then evaluate unseen remaining coordinates.
            totals[1:5] += np.array([1, exact, m, k])
            candidate = points(observer)
            for a, anchor in enumerate(ref):
                distances = np.linalg.norm(candidate - anchor, axis=1)
                if distances.min() > scale * row["rad"]:
                    continue
                unseen = np.delete(ref, a, axis=0)
                remaining = np.delete(candidate, distances.argmin(), axis=0)
                good = len(assign(remaining, unseen, scale * row["rad"])[0])
                totals[5:9] += np.array([1, exact, good, k - 1]) / k
    matrix = np.array(list(by_site.values()))
    sums = matrix.sum(0)
    measures = {
        "count_pass": (1, 0),
        "exact_set": (2, 0),
        "set_given_count": (2, 1),
        "points_given_count": (3, 4),
        "count_and_anchor_pass": (5, 0),
        "set_given_count_anchor": (6, 5),
        "unverified_points_given_count_anchor": (7, 8),
    }
    rng = np.random.default_rng(155)
    sample = rng.integers(len(matrix), size=(4000, len(matrix)))
    boot = matrix[sample].sum(1)
    out = {}
    for key, (a, b) in measures.items():
        valid = boot[:, b] > 0
        out[key] = dict(
            numerator=sums[a],
            denominator=sums[b],
            pct=100 * sums[a] / sums[b],
            interval=np.percentile(100 * boot[valid, a] / boot[valid, b], [2.5, 97.5]).tolist(),
        )
    out.update(images=len(rows), sites=len(matrix))
    return out


def main():
    obj = json.loads((WORK / "whole.json").read_text())
    rows = obj["rows"]
    result = dict(
        eligible=obj["counts"],
        main=metric(rows, 1),
        replay=replay(rows),
        radius_half=metric(rows, 0.5),
        radius_double=metric(rows, 2),
        by_count={str(j): metric([r for r in rows if len(r["ref"]) == j], 1) for j in range(2, 7)},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
