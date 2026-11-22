"""Replay a single time mark, scoring the selected split against other raters."""

import argparse
import hashlib
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

GRID = np.arange(3, 38) / 10
RADIUS = 0.3000001
ARMS = ["auto", "presence", "tap", "second"]
Example = namedtuple("Example", "uid target first features diff_features")


def rows(src):
    with open(src + ".jsonl") as f:
        return {v["id"]: v for v in map(json.loads, f)}


def code(uid, prefix):
    return int(hashlib.sha256((prefix + uid).encode()).hexdigest()[:8], 16)


def traces(row, task, start):
    if task == "action":
        times = [
            [
                b["start_time"]
                for b in a
                if b["label"].endswith(": Change of Action")
                and b["start_time"] == b["end_time"]
            ]
            for a in row["raw"]
        ]
    else:
        times = row["boundaries"]
    hits = []
    first = []
    for a in times:
        pos = np.array(a) - start
        pos = pos[(pos >= GRID[0]) & (pos <= GRID[-1])]
        first.append(pos.min() if len(pos) else -10.0)
        hits.append((abs(pos[:, None] - GRID) <= RADIUS).any(0))
    return np.stack(hits), np.array(first)


def curves(times, values, start):
    """Sample a curve on the decision grid with a second of padding on each side."""
    wide = np.interp(start + np.arange(-7, 48) / 10, times, values)
    seq = np.lib.stride_tricks.sliding_window_view(wide, 21)
    center = seq[:, 10]
    return np.column_stack(
        [
            center,
            seq[:, 7:14].mean(1),
            seq[:, 7:14].max(1),
            seq[:, :7].mean(1),
            seq[:, 14:].mean(1),
            np.full(len(center), center.mean()),
            np.full(len(center), center.max()),
        ]
    )


def prepare(task, with_diff):
    base, csn = rows("clips"), rows("efficient")
    diff = rows("diffgebd") if with_diff else {}
    media = json.loads(Path("available.json").read_text())
    if with_diff:
        assert media.keys() == diff.keys()
    categories = sorted({r["category"] for r in base.values()})
    groups = {"train": [], "test": [], "matched": []}
    for uid in sorted(base.keys() & csn.keys()):
        r, s = base[uid], csn[uid]
        if r["duration"] < 4 or not s["frame_count_match"]:
            continue
        # DDM samples every third frame and can stop three frames before the end.
        # Check coverage of the decision window instead of the tail padding.
        if r["ddm_times"][-1] < (r["duration"] - 4) / 2 + GRID[-1]:
            continue
        if uid in media and uid not in diff:
            continue
        split = "test" if code(uid, "split") % 10 < 3 else "train"
        if uid in media:
            split = "matched"
        start = (r["duration"] - 4) / 2
        hit, first = traces(r, task, start)
        other = (hit.sum(0) - hit) / (len(hit) - 1)
        scores = np.column_stack(
            [
                np.full_like(GRID, categories.index(r["category"])),
                GRID,
                curves(s["times"], s["scores"], start),
                curves(r["ddm_times"], r["ddm_scores"], start),
            ]
        )
        extra = (
            curves(diff[uid]["times"], diff[uid]["scores"], start)
            if uid in diff
            else None
        )
        donor = code(uid, "donor") % len(first)
        for j, time in enumerate(first):
            if split == "train" and j != donor:
                continue
            groups[split].append(Example(uid, other[j], time, scores, extra))
    return groups


def design(base, arm, first):
    if arm == "auto":
        return base
    when = np.repeat(first, len(GRID))
    x = np.column_stack([base, when >= 0])
    if arm == "presence":
        return x
    if arm == "second":
        when = np.where(when >= 0, np.floor(when) + 0.5, when)
    delta = when - np.tile(GRID, len(first))
    return np.column_stack([x, delta, np.abs(delta)])


def arrays(records):
    return np.stack([r.target for r in records]), np.array([r.first for r in records])


def boosted(categorical=True):
    return HistGradientBoostingRegressor(
        max_iter=100 if categorical else 50,
        max_depth=3 if categorical else 2,
        min_samples_leaf=100,
        l2_regularization=10,
        learning_rate=0.08,
        categorical_features=[0] if categorical else None,
        early_stopping=False,
        random_state=41,
    )


def broad(groups):
    y, t = arrays(groups["train"])
    x = np.vstack([r.features for r in groups["train"]]).astype("float32")
    fitted = {}
    for arm in ARMS:
        fitted[arm] = boosted().fit(design(x, arm, t), y.ravel())
    out = {}
    for split in ["test", "matched"]:
        records = groups[split]
        if not records:
            continue
        y, t = arrays(records)
        x = np.vstack([r.features for r in records]).astype("float32")
        p = {}
        for arm in ARMS:
            p[arm] = fitted[arm].predict(design(x, arm, t)).reshape(y.shape).clip(0, 1)
        for delay in [0.25, 0.50]:
            later = np.where(t >= 0, t + delay, t)
            p[f"delay_{delay}"] = (
                fitted["tap"]
                .predict(design(x, "tap", later))
                .reshape(y.shape)
                .clip(0, 1)
            )
        p["csn_raw"] = x[:, 2].reshape(y.shape)
        p["ddm_raw"] = x[:, 9].reshape(y.shape)
        out[split] = p
    return out


def matched(records, p):
    y, t = arrays(records)
    features = np.vstack([r.diff_features for r in records])
    # Matched clips were held out of the broad models' training set.
    base = np.column_stack([p["auto"].ravel(), features])
    fold = np.repeat([code(r.uid, "fold") % 5 for r in records], len(GRID))
    cp = {
        "diff_raw": features[:, 0].reshape(y.shape),
        "broad_auto": p["auto"],
        "broad_tap": p["tap"],
    }
    for arm in ARMS:
        x = base if arm == "auto" else np.column_stack([base, p[arm].ravel()])
        x = design(x, arm, t)
        pred = np.empty(y.size)
        for k in range(5):
            hold = fold == k
            model = boosted(categorical=False).fit(x[~hold], y.ravel()[~hold])
            pred[hold] = model.predict(x[hold])
        cp[arm] = pred.reshape(y.shape).clip(0, 1)
    return cp


def summarize(records, p):
    y, t = arrays(records)
    ids, groups = np.unique([r.uid for r in records], return_inverse=True)
    n = len(ids)
    sizes = np.bincount(groups)
    rng = np.random.default_rng(41)
    rnd = rng.integers(0, n, (2000, n))

    def total(a):
        return np.bincount(groups, weights=a, minlength=n) / sizes

    def measure(a, keep):
        numer = total(a * keep)
        denom = total(keep)
        b = numer[rnd].sum(1) / denom[rnd].sum(1)
        return [
            round(z, 6)
            for z in [numer.sum() / denom.sum(), *np.quantile(b, [0.025, 0.975])]
        ]

    rr = np.arange(len(y))
    idx = {arm: x.argmax(1) for arm, x in p.items()}
    idx["copy"] = np.where(t >= 0, np.abs(GRID - t[:, None]).argmin(1), idx["auto"])
    hit = {arm: y[rr, k] for arm, k in idx.items()}
    # Average of squared errors against the individual binary target labels.
    brier = {
        k: (v * v - 2 * y * v + y).mean(1)
        for k, v in p.items()
        if not k.endswith("_raw")
    }
    conflict = (t >= 0) & (np.abs(GRID[idx["auto"]] - t) > 0.60)
    measures = {
        "clips": n,
        "donors": len(records),
        "fraction_with_tap": total(t >= 0).mean(),
        "fraction_disjoint_given_tap": total(conflict).sum() / total(t >= 0).sum(),
    }
    for name, keep in [
        ("all", np.ones(len(y))),
        ("has_tap", t >= 0),
        ("disjoint", conflict),
    ]:
        measures[name] = {
            "hit": {
                k: round(total(v * keep).sum() / total(keep).sum(), 6)
                for k, v in hit.items()
            },
            "hit_delta": {
                k: measure(hit["tap"] - hit[k], keep)
                for k in ("auto", "presence", "copy")
            },
            "second_minus_auto": measure(hit["second"] - hit["auto"], keep),
        }
    measures["brier"] = {k: round(total(v).mean(), 6) for k, v in brier.items()}
    measures["brier_delta"] = measure(brier["tap"] - brier["auto"], np.ones(len(y)))
    if "broad_auto" in hit:
        measures["all"]["minus_broad_auto"] = {
            k: measure(hit[k] - hit["broad_auto"], np.ones(len(y)))
            for k in ("auto", "tap", "broad_tap")
        }
    return measures


def run(task, with_diff):
    groups = prepare(task, with_diff)
    preds = broad(groups)
    if with_diff:
        preds["matched"] = matched(groups["matched"], preds["matched"])
    result = {"train": len(groups["train"])}
    for k, v in preds.items():
        result[k] = summarize(groups[k], v)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diff", action="store_true")
    args = parser.parse_args()
    result = {t: run(t, args.diff) for t in ("action", "generic")}
    print(json.dumps(result, indent=2))
