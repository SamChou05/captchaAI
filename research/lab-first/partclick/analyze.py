"""Recompute semantic and downstream scores from archived measurements."""

import json
from pathlib import Path

import numpy as np


def pairs(data):
    result = {}
    allpairs = data["pairs"]
    assert len(allpairs) == 120
    names = [
        "reference",
        "spout",
        "roma_spout",
        "lid",
        "roma_lid",
        "roma_unprompted",
        "top",
        "center",
    ]
    for select in ["all", "both_visible"]:
        group = [r for r in allpairs if select == "all" or r["both_visible"]]
        scores = {}
        for name in names:
            values = [r["scores"].get(name) for r in group]
            scores[name] = {}
            for tol in [0.02, 0.05, 0.10]:
                kept = [s for s in values if s and s["residual"] <= tol]
                scores[name][str(tol)] = {
                    "pass": len(kept),
                    "useful": sum(v["error"] <= 0.05 for v in kept),
                    "within_2pct": sum(v["error"] <= 0.02 for v in kept),
                    "within_10pct": sum(v["error"] <= 0.1 for v in kept),
                }
        result[select] = {"n": len(group), "methods": scores}
    per_object = []
    for i in range(5):
        code = f"m{i}v00"
        g = data["cameras"][code]
        group = [r for r in allpairs if r["id"][1] == str(i) and r["both_visible"]]
        modes = {}
        for name in names:
            values = [r["scores"].get(name) for r in group]
            kept = [s for s in values if s and s["residual"] <= 0.05]
            modes[name] = [len(kept), sum(s["error"] <= 0.05 for s in kept)]
        distances = {
            name: round(
                float(np.linalg.norm(np.array(data[name][i]) - g["truth"]) / g["diag"]),
                5,
            )
            for name in ["multiview", "local", "aligned"]
        }
        per_object.append(
            {"visible_pairs": len(group), "counts": modes, "distances": distances}
        )
    result["per_object"] = per_object
    return result


def single(rows, surface):
    taps = {
        r["id"]: r["xy"]
        for r in map(json.loads, Path("spout.jsonl").read_text().splitlines())
    }
    output = {}
    for visible in [True, False]:
        vals = [r for r in rows if r["category"] == "mesh" and r["visible"] == visible]
        e2 = []
        e3 = []
        for r in vals:
            q = taps[r["id"]]
            g = surface["cameras"][r["id"]]
            e2.append(
                np.linalg.norm(np.array(q[0]) - r["xy"]) / r["length"] if q else np.inf
            )
            e3.append(
                np.linalg.norm(np.array(g["single"]) - g["truth"]) / g["diag"]
                if q
                else np.inf
            )
        output["visible" if visible else "occluded"] = {
            "n": len(vals),
            "2d_ok": int(np.sum(np.array(e2) <= 0.05)),
            "3d_ok": int(np.sum(np.array(e3) <= 0.05)),
        }
    return output


def ci(x):
    rng = np.random.default_rng(28521)
    n = len(x)
    samples = rng.integers(n, size=(5000, n))
    dist = x[samples].mean(axis=1) * 100
    return np.round([x.mean() * 100, *np.quantile(dist, [0.025, 0.975])], 3).tolist()


def transfer(rows, blend):
    d = dict(np.load("predictions.npz"))
    lookup = {r["id"]: r for r in rows}
    truth = np.array([lookup[k]["xy"] for k in d["test"]])
    cats = np.array([lookup[k]["category"] for k in d["test"]])
    length = np.array([lookup[k]["length"] for k in d["test"]])
    direct = d["xy"][d["names"] == "molmo_direct"][0]
    hard = np.linalg.norm(direct - truth, axis=-1) > 0.05 * length
    xy = (d["xy"] + direct) / 2 if blend else d["xy"]
    e = np.linalg.norm(xy - truth, axis=-1) / length
    # Second record of one exact duplicate and one visually confirmed product
    # image variant. Keep original 116-record results as a sensitivity check.
    keep = ~np.isin(d["test"], ["teapot_1", "kettle_electric_6"])
    all_errors = e
    e = e[:, keep]
    hard = hard[keep]
    cats = cats[keep]
    output = {}
    diff = {}
    human = e[d["names"] == "human_mesh"][0]
    for method in sorted(set(d["names"])):
        val = e[d["names"] == method]
        f = (val <= 0.05).sum(axis=1)
        output[method] = {
            "n": int(keep.sum()),
            "all_116_count": round(
                (all_errors[d["names"] == method] <= 0.05).sum(axis=1).mean(), 3
            ),
            "pck_05_count": round(f.mean(), 3),
            "draw_p05_p95": np.round(np.quantile(f, [0.05, 0.95]), 2).tolist(),
            "pck_10_count": round((val <= 0.10).sum(axis=1).mean(), 3),
            "categories": {
                c: round((val[:, cats == c] <= 0.05).sum(axis=1).mean(), 3)
                for c in sorted(set(cats))
            },
            "hard_correct": round((val[:, hard] <= 0.05).sum(axis=1).mean(), 3),
        }
        x = (human <= 0.05).astype(float) - (val <= 0.05).mean(axis=0)
        diff[method] = {"all": ci(x), "hard": ci(x[hard])}
    return {
        "hard_n": int(hard.sum()),
        "methods": output,
        "human_mesh_minus_method_pp": diff,
    }


def main():
    data = json.loads(Path("surface.json").read_text())
    rows = json.loads(Path("manifest.json").read_text())
    results = {
        "two_view": pairs(data),
        "one_view": single(rows, data),
        "transfer": transfer(rows, False),
        "fusion": transfer(rows, True),
    }
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
