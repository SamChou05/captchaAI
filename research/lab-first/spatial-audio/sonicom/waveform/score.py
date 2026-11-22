"""Score the same 1296 trials against intended direction and report descriptive uncertainty."""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime

import numpy as np

from fetch import ROOT, experiment, rows
from measure import key
from render import GRID


def unit(azi, ele):
    az, el = np.deg2rad(azi), np.deg2rad(ele)
    return np.column_stack(
        [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
    )


def original_match(data):
    stage = {}
    for path in (ROOT / "original").glob("*.csv"):
        with path.open(encoding="utf-8-sig") as f:
            for _ in range(5):
                next(f)
            for r in csv.DictReader(f):
                if int(r["Repetition"]) < 0:
                    continue
                person = path.name.split(" - ")[1][:5]
                stage[person, r["Time"], r["Repetition"], r["Trial"]] = r
    found = Counter()
    for r in data:
        t = stage.get((r["participant"], r["time"], r["repetition"], r["trial"]))
        if t is not None:
            assert r["hrtf_id"] == t["HRTF"]
            for k in ["azi_target", "ele_target", "azi_response", "ele_response"]:
                assert abs(float(r[k]) - float(t[k])) < 1e-5
            found[r["participant"]] += 1
    return found


def main(gap_ms):
    folder = ROOT / f"gap{gap_ms}"
    data = rows()
    assert len(data) == 1296 and set(Counter(key(r) for r in data).values()) == {3}
    panel = {key(r): r for r in csv.DictReader((folder / "panel.csv").open())}
    assert len(panel) == 432 and panel.keys() == set(map(key, data))
    for p in panel.values():
        assert (
            hashlib.sha256((folder / p["wav"]).read_bytes()).hexdigest() == p["sha256"]
        )
    found = original_match(data)
    assert len(found) == 17 and set(found.values()) == {72}
    results = {
        "original_rows_verified": sum(found.values()),
        "original_listeners_verified": len(found),
    }

    def col(k):
        return np.array([float(r[k]) for r in data])

    def pc(k):
        return np.array([float(panel[key(r)][k]) for r in data])

    who = np.array([r["participant"] for r in data])
    people = np.unique(who)
    best = np.array([r["condition"] == "Best" for r in data])
    source = unit(col("azi_target"), col("ele_target"))
    off = col("azi_target") % 180 != 0
    human = unit(col("azi_response"), col("ele_response"))
    side = {
        k: (pc(k) * source[:, 1] > 0)
        for k in next(iter(panel.values()))
        if k.endswith(("_db", "_us"))
    }
    side["human"] = source[:, 1] * human[:, 1] > 0
    assert np.array_equal(
        side["human"][off], (col("lat_response")[off] * col("lat_target")[off] > 0)
    )
    # Mirror convention reindexes an exhaustive balanced grid, are aggregate scores invariant?
    for cue in ["named_itd_us", "named_ild_db"]:
        mirrored = [float(panel[(*key(r)[:-1], -key(r)[-1] % 360)][cue]) for r in data]
        score = np.array(mirrored) * source[:, 1] < 0
        for person in people:
            for flag in [best, ~best]:
                selected = off & flag & (who == person)
                assert score[selected].sum() == side[cue][selected].sum()

    masks = {
        "all": np.ones(len(data), bool),
        "Best": best,
        "Worst": ~best,
        "original_17": np.isin(who, list(found)),
        "block_1": col("repetition") == 0,
    }

    def split(scores, mask):
        return {
            name: {
                "n": int((mask & m).sum()),
                **{k: int(x[mask & m].sum()) for k, x in scores.items()},
            }
            for name, m in masks.items()
        }

    results["side_counts"] = split(side, off)
    results["human_side_per_listener_out_of_60"] = sorted(
        int(side["human"][off & (who == p)].sum()) for p in people
    )
    grid = unit(*np.array(GRID).T)
    target_id = np.argmax(source @ grid.T, axis=1)
    direction = {"human": human}
    for method in ["binaural", "spectral"]:
        direction[method] = unit(pc(method + "_azimuth"), pc(method + "_elevation"))
    gce = {}
    exact = {}
    for method, pred in direction.items():
        gce[method] = np.rad2deg(
            np.arccos(np.clip(np.sum(source * pred, axis=1), -1, 1))
        )
        exact[method] = np.argmax(pred @ grid.T, axis=1) == target_id
    assert np.allclose(gce["human"], col("great_circle_error"))
    all_rows = masks["all"]
    results["nearest_of_33_counts"] = split(exact, all_rows)
    for tol in [15, 30]:
        results[f"within_{tol}_degrees"] = split(
            {k: v <= tol + 1e-6 for k, v in gce.items()}, all_rows
        )
    results["mean_gce_degrees"] = {
        name: {k: float(v[m].mean()) for k, v in gce.items()}
        for name, m in masks.items()
    }
    # Equal design per person; resample entire listeners, preserving their repeated trials and conditions.
    resample = np.random.default_rng(58).integers(
        0, len(people), size=(20000, len(people))
    )

    def boot(x):
        draws = np.asarray(x)[resample].mean(axis=1)
        return {
            "estimate": float(np.mean(x)),
            "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
        }

    def person_mean(x, mask):
        return np.array([x[mask & (who == p)].mean() for p in people])

    intervals = {}
    for k in ["named_itd_us", "named_ild_db"]:
        intervals[k + "_minus_human"] = boot(
            person_mean(side[k].astype(float) - side["human"], off)
        )
    for k, m, metric in [
        ("side", off, side["human"]),
        ("within30_same_off_midline", off, gce["human"] <= 30),
        ("within30_all", all_rows, gce["human"] <= 30),
    ]:
        intervals[k + "_human_best_minus_worst"] = boot(
            person_mean(metric, m & best) - person_mean(metric, m & ~best)
        )
    results["off_midline_within30_counts"] = split(
        {k: v <= 30 + 1e-6 for k, v in gce.items()}, off
    )
    intervals["spectral_minus_human_nearest33"] = boot(
        person_mean(exact["spectral"].astype(float) - exact["human"], all_rows)
    )
    results["listener_cluster_bootstrap_proportions"] = intervals
    intervals = []
    previous = {}
    for r in experiment():
        k = (r["participant"], r["repetition"])
        timestamp = datetime.strptime(r["time"], "%d/%m/%Y %H:%M:%S")  # noqa: DTZ007 (within-block wall-clock intervals)
        if (
            k in previous
            and r["condition"] in ("Best", "Worst")
            and float(r["ele_target"]) == 0
            and float(r["azi_target"]) % 180 != 0
        ):
            intervals.append((timestamp - previous[k]).total_seconds())
        previous[k] = timestamp
    results["previous_response_interval_seconds"] = {
        "n": len(intervals),
        "min_q1_median_q3_max": np.percentile(intervals, [0, 25, 50, 75, 100]).tolist(),
    }
    return results


if __name__ == "__main__":
    results = {f"gap{gap}": main(gap) for gap in (0, 100)}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
