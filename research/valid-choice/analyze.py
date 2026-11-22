"""Does the preference among two category-valid images teach a transferable similarity?"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def inputs(cache):
    with np.load(cache / "rankings.npz") as source:
        data = dict(source)
    cls, query, choices = data["classes"], data["query"], data["options"]
    good = cls[query, None] == cls[choices]
    data["same"] = good
    data["pass"] = good[np.arange(len(query)), data["rank"]]
    clip = np.load(cache / "imagenet_clip.npy")
    dot = np.empty(choices.shape)
    for i in range(0, len(query), 256):
        sl = slice(i, i + 256)
        dot[sl] = np.einsum("bd,bkd->bk", clip[query[sl]], clip[choices[sl]])
    data["margin"] = np.min(np.where(good, dot, np.inf), axis=1) - np.max(
        np.where(~good, dot, -np.inf), axis=1
    )
    data["two"] = good.sum(axis=1) == 2
    return data


def coarse(data):
    out = {}
    for protocol in [126, 127]:
        for threshold in [-1, 0, 0.1, 0.15, 0.2, 0.25, 0.3]:
            s = (
                (data["source"][:, 0] == protocol)
                & data["two"]
                & (data["margin"] >= threshold)
            )
            out[f"{protocol} >= {threshold}"] = {
                "trials": int(s.sum()),
                "pass": float(data["pass"][s].mean()),
                "people": len(np.unique(data["source"][s, 1])),
                "classes": len(np.unique(data["classes"][data["query"][s]])),
                "position0and1_valid": float(data["same"][s, :2].all(axis=1).mean()),
                "seconds_to_rank_record": float(np.median(data["rank_timestamp_s"][s])),
                "seconds_to_submit": float(np.median(data["rt_ms"][s]) / 1000),
            }
    return out


def calibrated_margin(data):
    """Select a margin targeting a 95% pass rate in the other worker/class folds."""
    rng = np.random.default_rng(732)
    use = (data["source"][:, 0] == 127) & data["two"]
    m, y = data["margin"][use], data["pass"][use]
    cls = data["classes"][data["query"][use]]
    person = data["source"][use, 1]
    cat_fold = (rng.permutation(1000) % 5)[cls]
    worker_fold = (rng.permutation(4000) % 5)[person]
    selected = np.zeros(len(m), dtype=bool)
    levels = np.array([-1, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35])
    chosen_levels = []
    for c in range(5):
        for p in range(5):
            train = (cat_fold != c) & (worker_fold != p)
            test = (cat_fold == c) & (worker_fold == p)
            for t in levels:
                candidates = y[train & (m >= t)]
                if len(candidates) >= 200 and candidates.mean() >= 0.95:
                    selected |= test & (m >= t)
                    chosen_levels.append(t)
                    break
    return {
        "n": int(selected.sum()),
        "pass": y[selected].mean(),
        "selected_thresholds": chosen_levels,
        "class95": interval(y[selected], cls[selected]),
        "worker95": interval(y[selected], person[selected]),
    }


def slot_audit(data):
    sample = (data["source"][:, 0] == 127) & data["two"] & (data["margin"] >= 0.25)
    first = sample & (data["source"][:, 3] == 0)
    accepted = sample & data["pass"]
    valid = data["same"][accepted]
    seed = (data["options"][accepted] < 1000) & valid
    assert np.all(seed.sum(axis=1) == 1)
    earlier = seed.argmax(axis=1) == valid.argmax(axis=1)
    selected = seed.argmax(axis=1) == data["rank"][accepted]
    return {
        "seed_selected_if_earlier": selected[earlier].mean(),
        "seed_selected_if_later": selected[~earlier].mean(),
        "batch_first_count": int(first.sum()),
        "batch_first_pass": data["pass"][first].mean(),
        "batch_first_submit_s": np.median(data["rt_ms"][first]) / 1000,
    }


def kernels(cache, index):
    cols = {}
    for name in ("clip", "dino3"):
        f = np.load(cache / f"imagenet_{name}.npy")[index]
        category = f.mean(axis=1, keepdims=True)
        for kind, z in [
            ("raw", f),
            ("class-centered", f - category),
            ("global-centered", f - f.mean(axis=(0, 1))),
        ]:
            h = unit(z)
            cols[f"{name}/{kind}"] = h @ h.swapaxes(1, 2)
        typical = np.einsum("cif,cf->ci", f, unit(category[:, 0, :]))
        cols[f"{name}/prototypical"] = typical[:, None, :]
    cols["equal-blend"] = (
        cols["clip/global-centered"] + cols["dino3/global-centered"]
    ) / 2
    cols["seed"] = (index < 1000)[:, None, :]
    return cols


def datasets(cache, data):
    cls = data["classes"]
    index = np.argsort(cls, kind="stable").reshape(1000, 50)
    assert np.all(cls[index] == np.arange(1000)[:, None])
    local = np.empty(len(cls), int)
    local[index] = np.arange(50)
    columns = kernels(cache, index)
    names = list(columns) + ["earlier-slot"]
    cube = np.stack(
        [np.broadcast_to(x, (1000, 50, 50)) for x in columns.values()], axis=-1
    )
    accepted = (
        (data["source"][:, 0] == 127)
        & data["two"]
        & data["pass"]
        & (data["margin"] >= 0.25)
    )
    groups = {}
    for name, mask in [("accepted", accepted), ("all8", ~data["two"])]:
        choices = data["options"][mask]
        policy = data["same"][mask]
        q = data["query"][mask]
        cat = cls[q]
        n = len(q)
        opts = choices[policy].reshape(n, -1)
        slot = np.broadcast_to(np.arange(8), policy.shape)[policy].reshape(n, -1)
        x = cube[cat[:, None], local[q, None], local[opts]]
        y = slot == data["rank"][mask, None]
        assert y.sum(axis=1).min() == 1
        groups[name] = {
            "x": np.concatenate((x, -slot[:, :, None]), axis=2),
            "y": y,
            "cat": cat,
            "pid": data["source"][mask, 1],
        }
    return groups, names


def accuracy(x, y):
    best = x == np.max(x, axis=1, keepdims=True)
    return (best * y).sum(axis=1) / best.sum(axis=1)


def fit_one(x, y):
    x = (x - x.mean(axis=1, keepdims=True)).reshape(-1, x.shape[-1])
    y = (y - y.mean(axis=1, keepdims=True)).ravel()
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    x = x / scale
    return np.linalg.solve(x.T @ x + 20 * np.eye(len(scale)), x.T @ y) / scale


def predict(groups, names):
    methods = [
        ("human", "accepted", False, False),
        ("automatic", "accepted", False, True),
        ("position-aware", "accepted", True, False),
        ("dedicated", "all8", False, False),
    ]
    out = {}
    for key, d in groups.items():
        scores = {
            name: accuracy(d["x"][:, :, j], d["y"]) for j, name in enumerate(names)
        }
        for method, *_ in methods:
            scores[method] = np.zeros(len(d["x"]))
        out[key] = scores
    seeds = (732, 733, 734)
    draws = 5
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cls = rng.permutation(1000) % 5
        people = rng.permutation(4000) % 5
        for c in range(5):
            for p in range(5):
                tests = {}
                training = {}
                for name, d in groups.items():
                    test = (cls[d["cat"]] == c) & (people[d["pid"]] == p)
                    tests[name] = (test, d["x"][test], d["y"][test])
                    ix = np.flatnonzero((cls[d["cat"]] != c) & (people[d["pid"]] != p))
                    training[name] = [
                        rng.choice(ix, 1024, replace=False) for _ in range(draws)
                    ]
                for method, source, position, auto in methods:
                    d = groups[source]
                    for indices in training[source]:
                        x = d["x"][indices]
                        y = d["y"][indices]
                        if auto:
                            z = x[:, :, names.index("equal-blend")]
                            y = z == z.max(axis=1, keepdims=True)
                        w = fit_one(x if position else x[:, :, :-1], y)
                        for key, (keep, a, b) in tests.items():
                            score = a @ w if position else a[:, :, :-1] @ w
                            out[key][method][keep] += accuracy(score, b) / (
                                draws * len(seeds)
                            )
    return out


def interval(x, group):
    _, ix = np.unique(group, return_inverse=True)
    counts = np.bincount(ix)
    totals = np.bincount(ix, weights=x)
    rng = np.random.default_rng(891)
    draw = rng.integers(len(counts), size=(2000, len(counts)))
    return np.quantile(
        totals[draw].sum(axis=1) / counts[draw].sum(axis=1), [0.025, 0.975]
    ).tolist()


def summarize(groups, scores):
    out = {}
    for key, metrics in scores.items():
        diffs = {}
        for label in (
            "clip/raw",
            "equal-blend",
            "automatic",
            "position-aware",
            "dedicated",
        ):
            gap = metrics["human"] - metrics[label]
            diffs[label] = {
                "mean": gap.mean(),
                "class95": interval(gap, groups[key]["cat"]),
                "worker95": interval(gap, groups[key]["pid"]),
            }
        out[key] = {
            "n": len(groups[key]["y"]),
            "accuracy": {k: float(v.mean()) for k, v in metrics.items()},
            "human_minus": diffs,
        }
    return out


def observations(data):
    by_source = {tuple(pair): i for i, pair in enumerate(data["source"][:, 2:4])}
    with Path(__file__).with_name("observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    samples = {"high": [], "lower": []}
    for r in rows:
        i = by_source[int(r["unit"]), int(r["position"])]
        order = [int(k) for k in r["order"]]
        assert sorted(order) == list(range(8))
        index = order["ABCDEFGH".index(r["choice"])]
        condition = "high" if data["margin"][i] >= 0.25 else "lower"
        samples[condition].append(
            (data["pass"][i], data["same"][i, index], data["rank"][i] == index)
        )
    return {
        k: {"n": len(v), "human_pass_model_pass_match": np.sum(v, axis=0).tolist()}
        for k, v in samples.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    data = inputs(cache)
    groups, names = datasets(cache, data)
    report = {
        "coarse": coarse(data),
        "calibration": calibrated_margin(data),
        "slot_audit": slot_audit(data),
        "observer": observations(data),
        "fine": summarize(groups, predict(groups, names)),
    }
    print(json.dumps(report, indent=2))
