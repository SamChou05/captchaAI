"""Freeze disjoint image-content folds before looking at verifier outputs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def make_split(root):
    hashes = {}
    source = pq.ParquetFile(root / "images.parquet")
    for batch in source.iter_batches(batch_size=10, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            hashes[row["image_id"]] = hashlib.sha256(row["image"]["bytes"]).hexdigest()

    counts = defaultdict(Counter)
    cols = ["image_id", "char"]
    for row in pq.read_table(root / "annotations.parquet", columns=cols).to_pylist():
        counts[row["image_id"]][row["char"]] += 1
    ids = sorted(counts)
    size = {key: sum(chars.values()) for key, chars in counts.items()}
    parents = {key: key for key in ids}

    def group(k):
        while parents[k] != k:
            k = parents[k]
        return k

    for j, a in enumerate(ids):
        for b in ids[:j]:
            common = sum((counts[a] & counts[b]).values())
            dice = 2 * common / (size[a] + size[b])
            if hashes[a] == hashes[b] or dice >= 0.85:
                left, right = sorted([group(a), group(b)])
                parents[right] = left

    cluster_sizes = Counter()
    for i in ids:
        cluster_sizes[group(i)] += size[i]
    priority = sorted(
        cluster_sizes,
        key=lambda k: (-cluster_sizes[k], hashlib.sha256(k.encode()).hexdigest()),
    )
    loads = [0] * 4
    folds = {}
    for k in priority:
        fold = loads.index(min(loads))
        folds[k] = fold
        loads[fold] += cluster_sizes[k]

    return {k: {"group": group(k), "fold": folds[group(k)]} for k in ids}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(json.dumps(make_split(ap.parse_args().root), indent=2))
