"""Freeze the development winner then evaluate a policy using held-out people and photos."""

import json
import sys
from pathlib import Path

import numpy as np
import policy
from dataset import Dataset


def text(x):
    return json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main(stage):
    d = Dataset(stage)
    params = dict(np.load("beta.npz"))
    features = policy.guesses(d, params)
    if stage == "dev":
        scores = policy.point(d, features)
        best = {k: policy.pick_best(scores, k) for k in policy.METRICS}
        return dict(meta=d.describe(), scores=scores, best=best)
    assert stage == "test"
    dev = json.loads(Path("dev.json").read_text())
    return policy.report(d, features, dev["best"])


if __name__ == "__main__":
    stage = sys.argv[1]
    v = main(stage)
    Path(stage + ".json").write_text(text(v))
