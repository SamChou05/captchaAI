"""Extract speed categories and their original listing order, dropping viewer metadata."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def agreement(counts):
    n = counts.sum(1)
    chance = np.square((counts / n[:, None]).mean(0)).sum()
    observed = ((counts * (counts - 1)).sum(1) / (n * (n - 1))).mean()
    return {
        "pair": observed,
        "marginal": chance,
        "kappa": (observed - chance) / (1 - chance),
    }


def extract(path):
    expected = "43ca65f8a5722fa91126682bcafabe41e70e0e0c95d9e6af24264587d9ab462a"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    source = pq.read_table(path).to_pylist()
    data = np.load("../dataset.npz")
    index = {r["FileName"].split("_")[0]: r for r in source}
    options = ["Time passes slow", "Time passes normal", "Time passes fast"]
    votes = [
        [options.index(v["selectedCategory"]) for v in index[i]["DetailedResults"]]
        for i in data["ids"]
    ]
    hist = np.array([np.bincount(v, minlength=3) for v in votes])
    prefix = np.array([v[:5] for v in votes])
    np.savez_compressed("labels.npz", ids=data["ids"], counts=hist, prefix=prefix)
    print(agreement(hist))
    y = data["counts"]
    print(agreement(np.column_stack([y[:, :2].sum(1), y[:, 2], y[:, 3:].sum(1)])))


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
