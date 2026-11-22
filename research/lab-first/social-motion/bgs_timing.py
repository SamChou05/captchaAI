"""Descriptive response times for the original three-video odd-one-out study."""

import csv
import json
from pathlib import Path

import numpy as np
import requests


def main():
    path = Path("all_triplets.csv")
    if not path.exists():
        r = requests.get(
            "https://raw.githubusercontent.com/garciakathy/bgs-finetuning/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity/all_triplets.csv",
            timeout=40,
        )
        r.raise_for_status()
        path.write_bytes(r.content)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 49484
    t = np.asarray([float(x["response_time"]) for x in rows])
    vals = {
        "trials": len(t),
        "median": float(np.median(t)),
        "p25": float(np.percentile(t, 25)),
        "p75": float(np.percentile(t, 75)),
    }
    Path("bgs_timing.json").write_text(json.dumps(vals, indent=2) + "\n")


if __name__ == "__main__":
    main()
