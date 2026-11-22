"""Check the discovery with the stricter four-person rule used in replication."""

from pathlib import Path
import json
import numpy as np
from common import aggregate, interval, bands_for
from cohorts import load
from design import sample, tags, columns, diff
from study import signals, values


def strict():
    data = load("discovery")
    obs = sample(data)
    source = columns(data)
    base = diff(source["mean"])[obs.ids]
    two = dict(signals(source, obs.ids, obs.source))["two"]
    n = len(data) // 2
    ids = np.unique(obs.ids)
    band = bands_for(tags(data)[ids])
    score = {
        k: aggregate(obs.ids, obs.weight, values(v, obs.target), n)[ids]
        for k, v in [("prior", base), ("two", two)]
    }
    return {
        "n": len(ids),
        "baseline": score["prior"][:, 0].mean(),
        "two": score["two"][:, 0].mean(),
        "gain": interval(band, score["two"][:, 0] - score["prior"][:, 0]),
    }


if __name__ == "__main__":
    result = strict()
    print(result)
    Path("discovery.json").write_text(json.dumps(result, indent=2) + "\n")
