"""Cross-parameter and cross-viewer timing decisions on the two NTT studies."""

import json
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np

from people import ROOT, save

DRAWS = 200


def features(grid):
    a, b = np.meshgrid(np.log(grid) / 0.7, np.log(grid) / 0.7, indexing="ij")
    x = np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], -1).reshape(-1, 6)
    return x


def samples(rng, x, y, teachers, old, keep, n):
    # n distinct parameter cells, one real response for each cell.
    candidates = np.flatnonzero(old)
    ordered = candidates[
        np.argsort(rng.random((DRAWS, len(candidates))), axis=1)[:, :n]
    ]
    label = y[rng.integers(len(y), size=ordered.shape), ordered]
    data = np.stack(
        [label, (label > 0.5).astype(float)] + [v[ordered] for v in teachers.values()],
        axis=-1,
    )
    first = x[ordered]
    tx = first.swapaxes(1, 2)
    weights = np.linalg.solve(tx @ first + np.eye(x.shape[1]), tx @ (data - 0.5))
    scores = x[keep] @ weights
    best = np.isclose(scores, scores.max(1, keepdims=True), atol=1e-10, rtol=0)
    chance = (best / best.sum(1, keepdims=True)).mean(0)
    return {
        f"{k}_{n}": col
        for k, col in zip(["human", "binary", *teachers], chance.T, strict=True)
    }


def argmax(v):
    take = np.isclose(v, v.max(), rtol=0, atol=1e-10)
    return take / take.sum()


def pool(keep, x, raw, other, old, rng, starts):
    preds = {k: argmax(v[keep]) for k, v in starts.items()}
    z = raw.mean(0)
    preds["direct_panel"] = argmax(z[keep])
    preds["direct_one_each"] = np.mean([argmax(t[keep]) for t in raw], axis=0)
    if other is not None:
        preds["other_group"] = argmax(other.mean(0)[keep])
    teachers = {k: v for k, v in starts.items() if k in ["physics", "video", "flow"]}
    for n in [1, 8, 32, 49]:
        preds.update(samples(rng, x, raw, teachers, old, keep, n))
    return preds


def compare(utility, baselines):
    n = len(next(iter(utility.values())))
    ids = np.random.default_rng(174).integers(n, size=(5000, n))
    effects = {}
    for k in (
        "binary_1",
        "binary_8",
        "binary_32",
        "human_1",
        "human_8",
        "human_32",
        "human_49",
        "direct_one_each",
        "direct_panel",
        "faster_ascent",
        "other_group",
    ):
        if k not in utility:
            continue
        for base in baselines:
            if base not in utility or k == base:
                continue
            d = utility[k] - utility[base]
            effects[k + " minus " + base] = {
                "gain": float(d.mean()),
                "ci95": np.quantile(d[ids].mean(1), [0.025, 0.975]).tolist(),
            }
    return {
        "people": n,
        "means": {k: float(a.mean()) for k, a in utility.items()},
        "differences": effects,
    }


def run_people(y, other, grid, mode, video):
    rng = np.random.default_rng(9182)
    orig = y.reshape(len(y), -1)
    other = None if other is None else other.reshape(len(other), -1)
    fold = rng.permutation(len(y)) % 5
    x = features(grid)
    a, b = x[:, 1], x[:, 2]
    one, two = np.indices((9, 9)).reshape(2, -1)
    phase = mode != "duration"
    pre = (
        {"physics": np.exp(-(a * a + b * b))}
        if phase
        else {"physics": np.exp(-((b - 0.5 * a) ** 2)), "native": np.exp(-b * b)}
    )
    targets = []
    if phase:
        flow = np.log(
            [r["flow_rms"] for r in json.loads((ROOT / "jump_flow.json").read_text())]
        )
        pre["flow"] = np.exp(-abs(flow - flow[40]))
        pre["video"] = np.exp(-np.abs(video))
        pre["video_normalized"] = np.exp(-abs(video - video[40]))
        pre["published_optimum"] = np.exp(-((a - np.log(1.19) / 0.7) ** 2) - b * b)
    if mode == "duration":
        for i in range(9):
            targets.append((np.where(one == i)[0], one != i))
    elif mode == "swaps":
        pre["faster_ascent"] = a - b
        for i, j in combinations(range(9), 2):
            keep = np.array([i * 9 + j, j * 9 + i])
            old = ~np.isin(one, [i, j]) & ~np.isin(two, [i, j])
            assert old.sum() == 49 and not old[keep].any()
            targets.append((keep, old))
    elif mode == "global":
        targets = [(np.arange(81), np.ones(81, dtype=bool))]
    predicted = defaultdict(lambda: np.zeros(len(orig)))
    for part in range(5):
        test = fold == part
        raw = orig[~test]
        for keep, old in targets:
            p = pool(keep, x, raw, other, old, rng, pre)
            for key, q in p.items():
                predicted[key][test] += orig[test][:, keep] @ q / len(targets)
    baselines = [
        "flow",
        "flow_32",
        "physics",
        "physics_32",
        "native",
        "video",
        "video_normalized",
        "video_32",
        "faster_ascent",
    ]
    out = compare(predicted, baselines)
    out["choices"] = len(targets)
    return out


def run():
    d = np.load(ROOT / "jump_ratings.npz")
    model = json.loads((ROOT / "jump_model.json").read_text())
    log = np.log([r["estimate"] for r in model])
    out = {}
    for source, other in [("intact", "scrambled"), ("scrambled", "intact")]:
        for mode in ["swaps", "global"]:
            out[source + "_" + mode] = run_people(
                d[source], d[other], d["grid"], mode, log
            )
    out["duration"] = run_people(d["height"], None, d["grid"], "duration", None)
    return out


if __name__ == "__main__":
    result = run()
    save("jumps.json", result, "--check" in sys.argv)
    for k, val in result.items():
        print(
            k,
            {
                name: round(v, 4)
                for name, v in val["means"].items()
                if name
                in [
                    "physics",
                    "video",
                    "video_normalized",
                    "published_optimum",
                    "direct_panel",
                    "direct_one_each",
                    "other_group",
                    "human_1",
                    "human_8",
                    "human_32",
                    "physics_32",
                    "video_32",
                    "native",
                ]
            },
        )
