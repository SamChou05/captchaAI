"""Replay horizontal listening trials against later, unprobed directions."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = {
    "Daugintis2025": ("Best", "Worst"),
    "Poole2025": ("Synthetic", "Kemar"),
    "Pirard2025": ("Synthetic", "Random"),
}
METHODS = (
    "default",
    "population",
    "prior",
    "flags",
    "passing_angle",
    "all_angle",
    "hindsight",
)
OFF_AXIS = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11])


def verify(base, fetch):
    for line in (HERE / "sources.tsv").read_text().splitlines():
        filename, checksum, url = line.split("\t")
        path = base / filename
        if fetch and not path.exists():
            with urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Unexpected downloaded contents for {filename}")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected local contents for {filename}")


def model_prior(path, filters):
    if not path.exists():
        return [np.nan, np.nan]
    features = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = row["target_HRTF"].split("_")[0]
            if key in filters:
                features[key].append([float(row["querr"]), float(row["rmsP"] or "nan")])
    assert all(len(features[key]) == 63 for key in filters)
    return np.nanmean(features[filters[1]], axis=0) - np.nanmean(
        features[filters[0]], axis=0
    )


def az_error(heard, target):
    return np.abs((heard - target + 180) % 360 - 180)


def side(az):
    az = az % 360
    return 0 if az in (0, 180) else (1 if az < 180 else -1)


def trials(base):
    sessions = defaultdict(list)
    with (base / "responses.csv").open() as f:
        for row in csv.DictReader(f):
            sessions[row["experiment"], row["participant"]].append(row)
    groups = defaultdict(list)
    timing = defaultdict(list)
    for (study, person), rows in sorted(sessions.items()):
        filters = [None, None]
        error = np.full((3, 2, 12), np.nan)
        passed = np.zeros_like(error, dtype=bool)
        last = None
        first = None
        for r in sorted(rows, key=lambda v: (int(v["repetition"]), int(v["trial"]))):
            block = int(r["repetition"])
            time = datetime.strptime(r["time"], "%d/%m/%Y %H:%M:%S")  # noqa: DTZ007  (within-block elapsed time only)
            delta = (
                (time - last[1]).total_seconds() if last and last[0] == block else None
            )
            last = (block, time)
            if r["condition"] not in PAIRS[study] or float(r["ele_target"]) != 0:
                continue
            cond = PAIRS[study].index(r["condition"])
            filters[cond] = r["hrtf_id"]
            target, heard = float(r["azi_target"]) % 360, float(r["azi_response"]) % 360
            assert target % 30 == 0
            idx = (block, cond, int(target / 30))
            assert np.isnan(error[idx])
            error[idx] = az_error(heard, target)
            if side(target):
                passed[idx] = side(heard) == side(target)
                if first is None:
                    first = bool(passed[idx])
                if delta is not None and delta >= 0:
                    timing[study].append(delta)
        assert np.isfinite(error).all() and first is not None
        prior = (
            model_prior(base / "priors" / f"{person}.csv", filters)
            if study == "Daugintis2025"
            else []
        )
        groups[study].append((person, error, passed, prior, first))
    return groups, timing


def predict(x, y):
    """Leave one listener out. All normalization and imputation are training-only."""
    n = len(y)
    if not x.shape[1]:
        return (y.sum() - y) / (n - 1)
    out = []
    for i in range(n):
        train = np.arange(n) != i
        t = x[train]
        count = np.isfinite(t).sum(axis=0)
        mu = np.nansum(t, axis=0) / np.maximum(1, count)
        centered = np.nan_to_num(x - mu)
        sd = centered[train].std(axis=0)
        z = centered / np.where(sd > 1e-10, sd, 1)
        a = z[train]
        intercept = y[train].mean()
        coef = np.linalg.solve(
            a.T @ a + (n - 1) * np.eye(a.shape[1]), a.T @ (y[train] - intercept)
        )
        out.append(intercept + z[i] @ coef)
    return np.array(out)


def compact_probes(flags, angles):
    # One feature per type, even with 20 observations. Keep matched directions.
    def paired_mean(a):
        gap = a[:, 1::2] - a[:, ::2]
        count = np.isfinite(gap).sum(axis=1)
        return np.where(count, np.nansum(gap, axis=1) / np.maximum(count, 1), np.nan)

    return (
        paired_mean(flags.astype(float)),
        paired_mean(np.where(flags, angles, np.nan)),
        paired_mean(angles),
    )


def replay(group, compact):
    people, errors, passes, prior, _ = zip(*group)
    err, passed, x = np.array(errors), np.array(passes), np.array(prior)
    for start in range(10):
        probes = OFF_AXIS[(start + np.array([0, 3, 7])) % 10]
        test = np.setdiff1d(np.arange(12), probes)
        assert len(test) == 9 and not np.intersect1d(test, probes).size
        later = err[:, 1:, :, :][:, :, :, test].mean(axis=(1, 3))
        gap = later[:, 1] - later[:, 0]
        pop = predict(x[:, :0], gap)
        fitted = predict(x, gap)
        for order in (0,) if compact else (0, 1):
            for budget in (2, 6, 20) if compact else (1, 2, 6):
                dirs = np.repeat(OFF_AXIS if budget == 20 else probes, 2)[:budget]
                cond = (order + np.arange(budget)) % 2
                flags = passed[:, 0, cond, dirs]
                angles = err[:, 0, cond, dirs]
                inputs = (
                    compact_probes(flags, angles)
                    if compact
                    else (flags, np.where(flags, angles, np.nan), angles)
                )
                coarse = np.column_stack((x, inputs[0]))
                fine = np.column_stack((coarse, inputs[1]))
                full = np.column_stack((coarse, inputs[2]))
                estimates = np.column_stack(
                    (
                        np.ones(len(gap)),
                        pop,
                        fitted,
                        predict(coarse, gap),
                        predict(fine, gap),
                        predict(full, gap),
                        gap,
                    )
                )
                switches = estimates < 0
                loss = np.where(switches, later[:, 1:2], later[:, :1])
                for i, person in enumerate(people):
                    yield budget, person, bool(flags[i].all()), loss[i], switches[i]


def summarize(rows):
    people = sorted({row[0] for row in rows})
    rng = np.random.default_rng(328)
    draws = rng.integers(0, len(people), size=(10000, len(people)))
    result = {}
    for subset in ["all", "all_pass"]:
        totals, counts, switches = [], [], []
        for p in people:
            selected = [
                (loss, switch)
                for who, ok, loss, switch in rows
                if who == p and (ok or subset == "all")
            ]
            counts.append(len(selected))
            totals.append(sum((loss for loss, _ in selected), np.zeros(len(METHODS))))
            switches.append(sum((s for _, s in selected), np.zeros(len(METHODS))))
        totals, counts = np.array(totals), np.array(counts)
        avg = totals.sum(axis=0) / counts.sum()
        rates = np.sum(switches, axis=0) / counts.sum()
        boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
        contrasts = {}
        j = METHODS.index("passing_angle")
        for name in ("default", "population", "prior", "flags"):
            i = METHODS.index(name)
            contrasts[name] = [
                round(float(v), 4)
                for v in [
                    avg[j] - avg[i],
                    *np.quantile(boot[:, j] - boot[:, i], [0.025, 0.975]),
                ]
            ]
        result[subset] = {
            "schedules": int(counts.sum()),
            "listeners": int(np.count_nonzero(counts)),
            "az_error_deg": dict(zip(METHODS, avg.round(4).tolist())),
            "switch_from_default_fraction": dict(zip(METHODS, rates.round(4).tolist())),
            "passing_angle_minus_comparator_deg_and_ci": contrasts,
        }
    return result


def main(base, fetch, compact):
    verify(base, fetch)
    groups, timing = trials(base)
    assert sum(map(len, groups.values())) == 58
    assert len({p for group in groups.values() for p, *_ in group}) == 34
    sides = {}
    buckets = defaultdict(lambda: defaultdict(list))
    for study, group in groups.items():
        sides[study] = {
            "sessions": len(group),
            "first_eligible_passed": sum(r[-1] for r in group),
            "off_axis_passed": int(sum(r[2].sum() for r in group)),
            "off_axis_count": len(group) * 60,
            "median_inter_record_s": float(np.median(timing[study])),
        }
        for budget, *row in replay(group, compact):
            buckets[study][budget].append(row)
            buckets["pooled"][budget].append(row)
    selection = {s: {k: summarize(v) for k, v in b.items()} for s, b in buckets.items()}
    print(
        json.dumps(
            {"side_check": sides, "selection": selection}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Post-hoc check using a single average paired gap",
    )
    args = parser.parse_args()
    main(args.base, args.fetch, args.compact)
