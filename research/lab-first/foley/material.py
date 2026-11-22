"""Choose a material-specific synthesis recipe for a held-out stimulus set."""

import csv
import json
from collections import defaultdict

import numpy as np

from common import CACHE, ROOT


def cases(file):
    with file.open() as f:
        data = list(csv.DictReader(f))
    materials = sorted({r[f"trial_{j}_true"] for r in data for j in range(168)})
    assert (
        len(data) == len({r["participant_id"] for r in data}) == 51
        and len(materials) == 7
    )
    labels = np.zeros((len(data), len(materials), 3, 8))
    sets = np.array([r["set_number"] for r in data])
    for i, r in enumerate(data):
        grid = defaultdict(list)
        for j in range(168):
            level = int(r[f"trial_{j}_condition"])
            m = r[f"trial_{j}_true"]
            grid[materials.index(m), level].append(r[f"trial_{j}_response"] == m)
        assert len(grid) == 21 and all(len(seq) == 8 for seq in grid.values())
        for (k, c), v in grid.items():
            labels[i, k, c] = v
    return labels, sets, materials


def run():
    import gzip

    archived = ROOT / "material_counts.json.gz"
    table = json.loads(gzip.decompress(archived.read_bytes()))
    sets = np.array(table["sets"])
    materials = table["materials"]
    counts = np.array(table["counts"])
    accuracy = counts / 8
    outcomes = {
        x: np.zeros_like(accuracy[:, :, 0])
        for x in ("recorded", "fitted", "full", "global", "all", "1", "8", "32")
    }
    for j, recipe in enumerate(["recorded", "fitted", "full"]):
        outcomes[recipe] = accuracy[:, :, j]
    rng = np.random.default_rng(12059)
    for key in sorted(set(sets)):
        test = sets == key
        train = ~test
        deltas = (counts[train, :, 2] - counts[train, :, 1]).sum(0)
        for i in range(len(materials)):
            pool = counts[train, i].sum(0)
            total = sum(train) * 8
            estimates = {
                "global": np.sign(deltas.sum() - deltas[i]),
                "all": np.sign(deltas[i]),
            }
            for n in [1, 8, 32]:
                obs = [rng.hypergeometric(v, total - v, n, 500) for v in pool[1:]]
                estimates[str(n)] = np.sign(obs[1] - obs[0]).mean()
            for name, v in estimates.items():
                w = 0.5 + 0.5 * v
                outcomes[name][test, i] = (1 - w) * accuracy[test, i, 1] + w * accuracy[
                    test, i, 2
                ]
    ids, idx = np.unique(sets, return_inverse=True)
    assert len(ids) == 32
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 5000).astype(float)[
        :, idx
    ]
    w /= w.sum(axis=1, keepdims=True)
    dif = {}
    for name in ["1", "8", "32", "all"]:
        for base in ["global", "full", "fitted"]:
            d = (outcomes[name] - outcomes[base]).mean(1)
            dif[name + " minus " + base] = {
                "point": d.mean(),
                "ci95": np.quantile(w @ d, [0.025, 0.975]).tolist(),
            }
    return {
        "participants": 51,
        "sets": 32,
        "material_counts": {
            m: counts[:, i].sum(0).tolist() for i, m in enumerate(materials)
        },
        "means": {k: v.mean() for k, v in outcomes.items()},
        "difference": dif,
    }


def build(file):
    import gzip

    x, s, mat = cases(file)
    r = {"sets": s.tolist(), "materials": mat, "counts": x.sum(3).astype(int).tolist()}
    (ROOT / "material_counts.json.gz").write_bytes(
        gzip.compress(json.dumps(r).encode(), mtime=0)
    )


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        build(CACHE / "tables/mit0")
    v = run()
    if "--check" in sys.argv:
        assert json.loads((ROOT / "material.json").read_text()) == v
    else:
        (ROOT / "material.json").write_text(json.dumps(v, indent=2) + "\n")
    print(v["means"])
