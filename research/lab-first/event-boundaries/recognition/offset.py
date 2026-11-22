"""Learn where to look relative to the first action mark using historical class labels."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import choices, evaluate, load
from learn import DRAWS, N, folds


def menu(d, a):
    base = choices(d, a)
    n = len(d["ids"])
    machine = {f"fixed{k}": np.broadcast_to(np.eye(10)[k], (n, 10)) for k in range(9)}
    machine["uniform4"] = base["uniform4"]
    for key in ("ddm", "csn", "diff", "motion"):
        machine[key] = np.pad(base[key], [(0, 0), (0, 1)])
    users = {}
    marks = d["action"]
    times = d["centers"]
    for k in (-1, -0.5, 0, 0.5, 1, "halfway"):
        point = (marks + 2) / 2 if k == "halfway" else marks + k
        point = np.where(np.isfinite(marks), point, 2)
        idx = abs(times[:, None, :] - point[:, :, None]).argmin(2)
        users[str(k)] = np.eye(10)[idx]
    return machine, users


def run(name):
    d, a = load(name)
    machine, users = menu(d, a)
    partition = folds(d["category"])
    valid = ~np.isnan(d["action"])
    expected = {
        k: (v * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
        for k, v in users.items()
    }
    scores = {**machine, **expected}
    chosen = {k: np.zeros_like(machine["uniform4"]) for k in ("auto", "allow_human")}
    hist = {k: Counter() for k in chosen}
    for f in np.unique(partition):
        test = partition == f
        for j in range(DRAWS):
            rng = np.random.default_rng(f * 400 + j)
            ix = rng.choice(np.flatnonzero(~test), size=N, replace=False)
            worker = np.where(valid[ix], rng.random(valid[ix].shape), -1).argmax(1)
            options = {k: v[ix] for k, v in machine.items()}
            options.update({k: v[ix, worker] for k, v in users.items()})
            merit = {
                k: tuple(float((v * a[t][ix]).sum()) for t in ("hit1", "p_true"))
                for k, v in options.items()
            }
            for mode, keys in [("auto", machine), ("allow_human", options)]:
                best = max(keys, key=merit.get)
                chosen[mode][test] += scores[best][test] / DRAWS
                hist[mode][best] += 1
    result = evaluate(
        d,
        a,
        {**chosen, "center": scores["fixed4"], "uniform4": scores["uniform4"]},
        "allow_human",
    )
    result["choices"] = hist
    return result


if __name__ == "__main__":
    print(json.dumps({k: run(k) for k in ("r3d", "mvit")}, indent=2))
