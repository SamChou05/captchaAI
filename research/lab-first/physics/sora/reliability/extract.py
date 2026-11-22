"""Read the nested vote and score columns only, verifying the parent clip cohort."""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load(source, cohort):
    with np.load(cohort) as data:
        ids = data["ids"]
        counts = data["counts"]
    cols = [
        "FileName",
        "DetailedResults.list.element.selectedCategory",
        "DetailedResults.list.element.userDetails.userScore",
    ]
    rows = pq.ParquetFile(source).read(columns=cols).to_pylist()
    items = {}
    for row in rows:
        uid = row["FileName"].split("_")[0]
        if uid not in ids:
            continue
        assert uid not in items
        votes = row["DetailedResults"]
        assert all(set(v["userDetails"]) == {"userScore"} for v in votes)
        items[uid] = sorted(
            (float(v["userDetails"]["userScore"]), 6 - int(v["selectedCategory"][0]))
            for v in votes
        )
    assert len(items) == len(ids) == 180
    n = max(map(len, items.values()))
    scores = np.full((len(ids), n), np.nan)
    votes = np.zeros((len(ids), n), np.uint8)
    for i, uid in enumerate(ids):
        pairs = items[uid]
        scores[i, : len(pairs)], votes[i, : len(pairs)] = np.array(pairs).T
        assert np.array_equal(np.bincount(votes[i], minlength=6)[1:], counts[i])
    assert (
        np.array_equal(np.isfinite(scores), votes > 0)
        and np.nanmin(scores) >= 0
        and np.nanmax(scores) <= 1
    )
    return ids, scores, votes


if __name__ == "__main__":
    ids, scores, votes = load(sys.argv[1], sys.argv[2])
    print("ranges", np.nanquantile(scores, [0, 0.25, 0.5, 0.75, 1]))
    high = scores >= np.nanquantile(scores, 0.75)
    print("high distribution", np.bincount(high.sum(1)))
    print("unique score values", len(np.unique(scores[np.isfinite(scores)])))
    np.savez_compressed(Path("votes.npz"), ids=ids, score=scores, ratings=votes)
