"""Join unedited wildlife photographs, automatic outputs and deidentified first-slide times."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from birds import photos

# Descriptors measured from the photographs by the original study.
COV = [
    "adultarea",
    "nearPatternDiff",
    "wholePatternDiff",
    "nearLumDiff",
    "wholeLumDiff",
    "adultlumMean",
    "adultlumSD",
    "nearlumMean",
    "nearlumSD",
    "wholelumMean",
    "wholelumSD",
]


def rows(name):
    return {
        v["id"]: v
        for v in map(json.loads, Path(name + ".jsonl").read_text().splitlines())
    }


def main():
    cols = [
        "individual",
        "nest",
        "species",
        "played_before",
        "firstSlide",
        "slide",
        "success2Chances",
        "time",
        *COV,
    ]
    source = pd.read_csv("Adult Nightjar Data.csv", usecols=cols)
    assert (source.success2Chances == 1).all()
    clean = source.query("species == 'monkey' and played_before == 0 and slide == 1")
    assert (
        len(clean) == clean.individual.nunique() == 2089 and clean.firstSlide.min() == 1
    )
    qwen = rows("qwen")
    detectors = {key: rows(key) for key in ["biref512", "biref1024"]}
    items = []
    for uid, (_, box) in photos().items():
        data = clean[clean.nest == uid]
        assert len(data) >= 20 and (data[COV].nunique() == 1).all()
        vals = data.iloc[0][COV].astype(float).to_dict()
        vals.update(width=box[2], height=box[3])
        p = np.array(qwen[uid]["p"])
        assert p.shape == (5, 5) and np.allclose(p.sum(1), 1)
        for j, value in enumerate(p.mean(0)):
            vals[f"qwen_{j}"] = float(value)
        for k, model in detectors.items():
            v = model[uid]["metrics"]
            assert len(v) == 5
            for key in v[0]:
                vals[k + "_" + key] = float(np.mean([x[key] for x in v]))
        items.append({"photo": uid, "features": vals, "ms": sorted(data.time.tolist())})
    assert len(items) == 38 and sum(len(item["ms"]) for item in items) == 2088
    Path("items.jsonl").write_text(
        "".join(json.dumps(item, allow_nan=False) + "\n" for item in items)
    )


if __name__ == "__main__":
    main()
