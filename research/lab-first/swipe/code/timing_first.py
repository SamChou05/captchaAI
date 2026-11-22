"""Check recognition on the earliest retained contributions to ClearFlow."""

import json

import numpy as np
from executorch.runtime import Runtime

from calibrate import data, reference, score
from encode import encode
from synth import OUT, build_vocab
from time_study import ROOT

if __name__ == "__main__":
    layout = "clearflow"
    buf = np.load(ROOT / f"{layout}_data.npz")
    rows = json.loads(str(buf["items"]))
    index = build_vocab(layout, rows, "en")
    subset = [i for i, r in enumerate(rows) if r["first"]]
    ids = [rows[j]["id"] for j in subset]
    labels = [index[rows[j]["word"]] for j in subset]
    np.savez_compressed(
        OUT / "clearflow_first.npz", ids=ids, xy=buf["xy"][subset], label=labels
    )
    net = (
        Runtime.get()
        .load_program("weights/honorable_sturgeon/model_fp32.pte")
        .load_method("forward")
    )
    encode(layout, net, ["first"])
    ok = score(data(layout, "first"), reference())[:, 0]
    (ROOT / "accepted.json").write_text(json.dumps([i for i, v in zip(ids, ok) if v]))
    print(sum(ok), len(ids))
