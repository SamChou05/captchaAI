"""Fit forecasts of real listener accuracy and test on the third rendering condition."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import DIRECTIONS, GRID, angle
from learn import predict
from verify import bootstrap, diff, masks


def cone(lateral):
    c = lateral[:, None] ** 2
    cos = c + (1 - c) * np.cos(np.linspace(0, 2 * np.pi, 2048, endpoint=False))
    e = np.rad2deg(np.arccos(cos.clip(-1, 1)))
    return np.column_stack([e.mean(-1), (e < 45).mean(-1)])


def review(indices, truth, preds, cluster):
    # Row index groups define complete review queues. Average distinct allocations
    # only after making the queue selection within an allocation.
    summary = {}
    for metric in ["auc", "yield"]:
        values = {}
        for name, scores in preds.items():
            means = []
            ids = []
            for i in np.unique(indices):
                mask = indices == i
                s = scores[:, mask].round(8)
                failures = truth[mask]
                if metric == "auc":
                    if failures.all() or not failures.any():
                        continue
                    cmp = s[:, failures, None] - s[:, None, ~failures]
                    means.append(((cmp > 0) + 0.5 * (cmp == 0)).mean())
                else:
                    k = int(np.ceil(mask.sum() / 4))
                    cutoff = np.sort(s, axis=-1)[:, -k, None]
                    above = s > cutoff
                    ties = s == cutoff
                    weight = above + ties * (
                        (k - above.sum(axis=1, keepdims=True))
                        / ties.sum(axis=1, keepdims=True)
                    )
                    means.append((weight @ failures).mean() / k)
                ids.append(i)
            values[name] = np.array(means)
        n = len(values["human"])
        weights = bootstrap(cluster[ids], np.zeros(n))
        summary[metric] = {
            "groups": n,
            "scores": {k: v.mean() for k, v in values.items()},
            "differences": {
                k: diff(values["human"] - v, weights)
                for k, v in values.items()
                if k != "human"
            },
        }
    return summary


def inputs():
    bank = np.load("specialist.npz")
    v = bank["points"]
    target = DIRECTIONS[None, :, None]
    err = angle(target, v)
    y = np.stack([err, (err < 45).astype(float)], axis=-1)
    passed = target[..., 1] * v[..., 1] > 0
    uncond = y.mean(2)
    cond = ((y * passed[..., None]).sum(2) + uncond) / (passed.sum(2)[..., None] + 1)
    np.savez_compressed(
        "calibration.npz", heads=bank["heads"], unconditional=uncond, conditional=cond
    )


def data():
    src = [np.load("trials.npz"), np.load("evaluation.npz")]
    d = {k: np.concatenate([s[k] for s in src]) for k in src[0]}
    bank = np.load("calibration.npz")
    h = np.searchsorted(bank["heads"], d["head"])
    j = d["index"]
    q = DIRECTIONS[j]
    error = angle(q, d["human"])
    sim = bank["unconditional"][h, j]
    cond = bank["conditional"][h, j]
    y = np.column_stack([error, error < 45])
    f = np.column_stack([q[:, 0], abs(q[:, 1]), q[:, 2], abs(q[:, 2]), sim])
    return d, f, {"human": y, "synthetic": sim, "conditional": cond}


def trial_blocks(d, eligible):
    train = d["method"] != "eu"
    dst = ~train & eligible
    loc = np.column_stack([d["person"], GRID[d["index"], 0]])
    for label in np.unique(loc[dst], axis=0):
        test = dst & (loc == label).all(1)
        tr = eligible & train & (loc != label).all(1)
        for field in ["voice", "sentence", "head"]:
            tr &= ~np.isin(d[field], d[field][test])
        assert tr.sum() >= 128
        yield np.flatnonzero(test), np.flatnonzero(tr)


def forecast(x, y, analytic, test, pool, rng, ok, side):
    obs = y["human"][test]
    direct = y["synthetic"][test]
    n_passed = []
    preds = defaultdict(list)
    for _ in range(20):
        train = rng.choice(pool, 128, replace=False)
        selected = train[ok[train]] if side else train
        n_passed.append(len(selected))
        f = predict(x, y, selected, test)
        f["geometry"] = predict(x[:, :4], {"human": y["human"]}, selected, test)[
            "human"
        ]
        f["cone"] = analytic[test]
        measurements = y["human"][selected]
        median = np.array([np.median(measurements[:, 0]), measurements[:, 1].mean()])
        f["median"] = np.broadcast_to(median, obs.shape)
        forecast = y["synthetic"][selected]
        dx = forecast - forecast.mean(axis=0)
        slope = (dx * measurements).sum(axis=0) / (dx * dx).sum(axis=0)
        f["affine"] = measurements.mean(0) + (direct - forecast.mean(0)) * slope
        bias = (y["human"][selected] - y["synthetic"][selected]).mean(0)
        f.update(
            specialist=direct,
            mean=np.broadcast_to(y["human"][selected].mean(0), obs.shape),
            offset=direct + bias,
        )
        for name, v in f.items():
            preds[name].append(np.clip(v, [0, 0], [180, 1]))
    return preds, n_passed


def grouped_review(d, x, y, analytic, eligible, ok, side):
    az = GRID[d["index"], 0]
    dst = eligible & (d["method"] == "eu")
    src = eligible & ~dst
    rng = np.random.default_rng(443192)
    buckets = {
        "person": np.column_stack([d["person"], az // 40 % 3]),
        "index": np.column_stack([d["index"], d["person"] % 3]),
    }
    result = {}
    for unit, loc in buckets.items():
        queue = defaultdict(list)
        labels = np.unique(loc[dst], axis=0)
        indices = []
        truth = []
        sizes = []
        for i, label in enumerate(labels):
            test = np.flatnonzero(dst & (loc == label).all(1))
            pool = src & ~np.isin(az, az[test])
            for name in ["voice", "sentence", "head", "person"]:
                pool &= ~np.isin(d[name], d[name][test])
            tr = np.flatnonzero(pool)
            assert len(tr) >= 128
            preds, _ = forecast(x, y, analytic, test, tr, rng, ok, side)
            indices.extend([i] * len(test))
            truth.extend(y["human"][test, 1] == 0)
            sizes.append(len(test))
            for arm, v in preds.items():
                queue[arm].append(1 - np.asarray(v)[:, :, 1])
            queue["height"].append(x[test, 3][None, :])
            queue["midline"].append(1 - x[test, 1][None, :])
            queue["both"].append((1 - x[test, 1] + x[test, 3])[None, :] / 2)
        risks = {arm: np.concatenate(v, axis=1) for arm, v in queue.items()}
        result[unit] = review(np.array(indices), np.array(truth), risks, labels[:, 0])
        result[unit]["queue_sizes"] = [min(sizes), max(sizes)]
    return result


def solve(side):
    d, x, y = data()
    eligibility, outcomes = masks(d)
    ok = outcomes["side"]["human"]
    eligible = eligibility["side"] if side else np.ones(len(x), bool)
    rng = np.random.default_rng(93719)
    dex, group, passed, pool_sizes = [], [], [], []
    fore = defaultdict(lambda: defaultdict(list))
    route = defaultdict(list)
    analytic = cone(x[:, 1])
    for test, pool in trial_blocks(d, eligible):
        pool_sizes.append(len(pool))
        dex.extend(test)
        obs = y["human"][test]
        preds, counts = forecast(x, y, analytic, test, pool, rng, ok, side)
        passed.extend(counts)
        if len(test) > 1:
            group.append(test[0])
            route["random"].append(obs[:, 0].mean())
            route["level"].append(obs[np.abs(GRID[d["index"][test], 1]).argmin(), 0])
        for name, li in preds.items():
            pred = np.asarray(li)
            err = pred - obs
            losses = {
                "mae": abs(err[:, :, 0]),
                "mse": err[:, :, 0] ** 2,
                "brier": err[:, :, 1] ** 2,
            }
            for metric, z in losses.items():
                fore[metric][name].extend(z.mean(0))
            if len(test) > 1 and name not in ["mean", "median"]:
                v = pred[:, :, 0].round(8)
                pick = v == v.min(axis=1, keepdims=True)
                route[name].append(((pick @ obs[:, 0]) / pick.sum(axis=1)).mean())

    def report(index, loss):
        w = bootstrap(d["person"][index], GRID[d["index"][index], 0])
        human = np.array(loss["human"])
        return {
            "n": len(index),
            "scores": {k: np.mean(v) for k, v in loss.items()},
            "differences": {
                k: diff(human - v, w) for k, v in loss.items() if k != "human"
            },
        }

    use = np.zeros(len(d["person"]), bool)
    use[dex] = True
    use &= eligibility["side"]
    summary = {
        "mean_passed": np.mean(passed),
        "pool_size": [min(pool_sizes), max(pool_sizes)],
        "lateral_trials": int(use.sum()),
        "lateral_passes": {
            k: int(scores[use].sum()) for k, scores in outcomes["side"].items()
        },
    }
    checks = grouped_review(d, x, y, analytic, eligible, ok, side)
    return {
        "summary": summary,
        "forecasts": {m: report(dex, v) for m, v in fore.items()},
        "placement": report(group, route),
        "review": checks,
    }


def main():
    out = {"full": solve(False), "side": solve(True)}
    Path("calibrated.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
