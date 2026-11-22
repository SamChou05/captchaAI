import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

CACHE_SHA = "14c516c13836461a06bfa5bd83392f7d77432bf64cc430338eaa20c50236ba0a"


def js(filename):
    return json.loads(Path(filename + ".js").read_text().split("=", 1)[1].strip(" ;\n"))


def source():
    with open("cache.gz", "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == CACHE_SHA
    cache = joblib.load("cache.gz")
    acts = np.asarray(cache["actions"], dtype=np.float64)
    # Values were serialized as float32. Cast up for the original mapper's integer quantization.
    pixel = np.column_stack(
        [
            np.floor(255 * acts[:, 0]),
            256 - np.floor(255 * acts[:, 1]),
            np.rint(2 + 30 * acts[:, 2]),
        ]
    ).astype(int)
    levels = {v["task_id"]: v["bodies"] for v in js("all_trial_info")}
    statuses = {uid: cache["statuses_per_task"][uid] for uid in sorted(levels)}
    study = sorted(r["task_id"] for condition in js("trial_ids") for r in condition)
    train = sorted(set(levels) - set(study))
    assert (
        len(study) == len(set(study)) == 125
        and len(train) == 2375
        and pixel.shape == (100000, 3)
    )
    return levels, statuses, pixel, train, study


def counts(statuses, pixels, ids):
    radii = pixels[:, 2]
    succ = np.array([np.bincount(radii[statuses[k] > 0], minlength=33) for k in ids])
    valid = np.array([np.bincount(radii[statuses[k] != 0], minlength=33) for k in ids])
    return succ, valid


def fixed(statuses, pixels, train):
    succ, _valid = counts(statuses, pixels, train)
    return int((succ > 0).sum(axis=0).argmax())


def chance(success, valid, k):
    # Expected cumulative success for a uniform sample of up to k legal actions
    # from the cache, without replacement. Handle exhausted or empty banks.
    prob = np.ones(len(success))
    for j in range(k):
        prob *= np.where(
            valid > j, np.maximum(0, valid - j - success) / np.maximum(1, valid - j), 1
        )
    return 1 - prob


def describe(s, n):
    return {
        "coverage": int((s > 0).sum()),
        "levels": len(n),
        "at": {str(k): float(chance(s, n, k).mean()) for k in (1, 10, 100)},
    }


def first_success(status):
    ix = np.flatnonzero(status > 0)
    return int(np.count_nonzero(status[: ix[0] + 1])) if len(ix) else None


def same_center(states, pixels, ids, r):
    # Intersect the exact integer centers represented at r with other radii.
    coords = pixels[:, 0] * 257 + pixels[:, 1]
    select = np.flatnonzero(pixels[:, 2] == r)
    match = np.full(257**2, -1, dtype=int)
    match[coords[select]] = select
    paired = match[coords]
    valid = (pixels[:, 2] != r) & (paired != -1)
    keep = miss = invalid = levels = 0
    rates = []
    for uid in ids:
        state = states[uid]
        win = state[paired[valid & (state > 0)]]
        if not len(win):
            continue
        levels += 1
        keep += int((win > 0).sum())
        invalid += int((win == 0).sum())
        miss += int((win < 0).sum())
        rates.append(float((win > 0).mean()))
    return {
        "other_radius_entries_with_exact_match": int(valid.sum()),
        "represented_levels": levels,
        "kept": keep,
        "valid_failure": miss,
        "invalid": invalid,
        "mean_level_retention": np.mean(rates),
    }


def evaluate(states, pixels, train, study):
    rad = fixed(states, pixels, train)
    st, nt = counts(states, pixels, train)
    best_first = int(np.mean(st / np.maximum(nt, 1), axis=0).argmax())
    results = {"radius_coverage": rad, "radius_uniform_first": best_first}
    for split, ids in [("other_variants", train), ("study", study)]:
        s, n = counts(states, pixels, ids)
        hit = s.sum(1)
        total = n.sum(1)
        variable = describe(hit, total)
        missing = [uid for uid, count in zip(ids, hit, strict=True) if count == 0]
        first = [first_success(states[uid]) for uid in ids]
        tries = [n for n in first if n is not None]
        # Compare distinct radius constraints at identical budget of legal rollouts.
        # Also truncate the variable bank to the valid count available at the fixed radius.
        matched_size = sum(
            np.any(states[uid][states[uid] != 0][:m] > 0)
            for uid, m in zip(ids, n[:, rad], strict=True)
        )
        results[split] = {
            "variable": variable,
            "missing": missing,
            "first_valid_success": {
                "median": float(np.median(tries)),
                "max": max(tries),
                "total": sum(tries),
            },
            "fixed_coverage": describe(s[:, rad], n[:, rad]),
            "fixed_best_uniform": describe(s[:, best_first], n[:, best_first]),
            "matched_size_variable_coverage": int(matched_size),
            "uniform_legal_success_by_radius": np.mean(
                s / np.maximum(n, 1), axis=0
            ).tolist(),
            "coverage_by_radius": (s > 0).sum(0).tolist(),
            "projection": same_center(states, pixels, ids, rad),
        }
    return results
