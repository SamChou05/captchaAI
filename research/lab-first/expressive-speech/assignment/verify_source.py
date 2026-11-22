"""Confirm the full metadata join against original human records and clip bytes."""

import ast
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq


def check(folder):
    manifest = pq.read_table(folder / "emonet_labels.parquet").to_pylist()
    digests = defaultdict(set)
    items = Counter()
    item_styles = Counter()
    n = 0
    for index in range(3):
        for block in pq.ParquetFile(folder / f"{index}.parquet").iter_batches(16):
            for row in block.to_pylist():
                r = manifest[n]
                name = row["audioId"]["path"]
                assert name == r["audio_path"]
                data = sha256(row["audioId"]["bytes"]).digest()
                digests[name].add(data)
                items[data] += 1
                item_styles[(data, r["label"])] += 1
                ordered = ast.literal_eval(row["label"])
                votes = {}
                for part in ordered:
                    assert len(part) == 1
                    for person, val in part.items():
                        assert len(val) == 1
                        label, score = next(iter(val.items()))
                        assert label == r["label_raw"]
                        votes[person] = score
                assert votes == json.loads(r["ratings"])
                assert list(votes) == sorted(votes)
                n += 1
    assert n == len(manifest)
    return {
        "sorted_rater_lists_and_exact_joins": n,
        "unique_file_names": len(digests),
        "repeated_audio_and_style": sum(v > 1 for v in item_styles.values()),
        "unique_audio_hashes": len(items),
        "repeated_hashes": sum(i > 1 for i in items.values()),
        "names_with_different_content": sum(len(v) > 1 for v in digests.values()),
    }


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
