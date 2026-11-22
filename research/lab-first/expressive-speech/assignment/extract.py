"""Extract anonymized assignment signatures, per-style votes and matched model guesses."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main(folder):
    sys.path[:0] = [str(folder), str(folder.parent)]
    from bounds import guesses, predict

    records = pq.read_table(folder / "emonet_labels.parquet").to_pylist()
    human = np.full((len(records), 6), -1, dtype=np.int8)
    for i, row in enumerate(records):
        for k, v in json.loads(row["ratings"]).items():
            human[i, int(k.split("-")[-1]) - 1] = v
    d = dict(np.load(folder / "short.npz"))
    assert np.array_equal(human[d["case"]], d["human"])
    out = {
        "human": human,
        "style": np.array([r["label"] for r in records]),
        "duration": np.array([r["duration_sec"] for r in records]),
        "stem": np.unique(
            [r["audio_path"].split("_")[0] for r in records], return_inverse=True
        )[1],
        "filename": np.unique([r["audio_path"] for r in records], return_inverse=True)[
            1
        ],
        "index": d["case"],
    }
    for k in (2, 3):
        mask = d["duration"] <= k
        subset = {
            key: x if key.startswith("long_") or key == "donor" else x[mask]
            for key, x in d.items()
        }
        out["index" + str(k)] = subset["case"]
        for name, v in guesses(predict(subset), "presence").items():
            out[str(k) + "_" + name] = v
    np.savez_compressed("evidence.npz", **out)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
