"""Extract features of native and metrical beat grids, without music files."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

K = [1, 2, 4, 8]
TAKES = ["cold1", "cold2", "cold4", "warm1", "warm2", "warm4", "first15", "full"]


def csvrows(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        yield from csv.DictReader(f)


def read(root):
    info = {
        r["stem_id"]: r["source_country"]
        for r in csvrows(root / "stimuli_index_globalmood200.csv")
    }
    trials = {
        (r["stem_id"], r["participant"]): r
        for r in csvrows(root / "taps/globalmood200_trials.csv.gz")
    }
    out = defaultdict(list)
    for r in csvrows(root / "taps/globalmood200_taps.csv.gz"):
        out[r["stem_id"], r["participant"]].append(float(r["tap_time_s"]))
    assert (
        len(info) == 200
        and len(trials) == len(out) == 23493
        and sum(map(len, out.values())) == 1201342
    )
    seqs = defaultdict(dict)
    panels = {}
    for key, row in trials.items():
        stem, pid = key
        t = np.array(out[key])
        assert len(t) == int(row["n_taps"]) and np.all(np.diff(t) >= 0)
        assert t[0] >= 0 and t[-1] <= 30
        panels[pid] = row["country_panel"]
        seqs[stem][pid] = t
    assert len(panels) == 746
    auto = []
    for file in ["algorithm_beats", "beat_this_algorithm_beats"]:
        d = defaultdict(list)
        for r in csvrows(root / "stage_inputs/globalmood200" / (file + ".csv")):
            d[Path(r["wav"]).stem].append(float(r["beat_time_s"]))
        assert all(np.all(np.diff(g) > 0) for g in d.values())
        auto.append({s: np.array(t) for s, t in d.items()})
    return info, seqs, panels, auto


def f1(a, b):
    # Maximally match sorted events with 70 ms tolerance (each used once).
    j = m = 0
    for x in a:
        while j < len(b) and b[j] < x - 0.070000001:
            j += 1
        if j >= len(b):
            break
        if b[j] <= x + 0.070000001:
            j += 1
            m += 1
    return 2 * m / (len(a) + len(b)) if m else 0.0


def region(x, start, end):
    return x[(x >= start) & (x < end)]


def period(x):
    return np.median(np.diff(x)) if len(x) > 1 else np.nan


def grids(a, b):
    result = [a, b]
    for grid in (a, b):
        off = (grid[:-1] + grid[1:]) / 2
        result.extend([grid[::2], grid[1::2], off, np.sort(np.r_[grid, off])])
    return result


def grid_features(candidates):
    # Input consists solely of the two frozen, full-excerpt tracker outputs.
    native = candidates[:2]
    shared = [np.log(period(v)) for v in native] + [f1(*native)]
    result = []
    for j, g in enumerate(candidates):
        kind = 0 if j < 2 else 1 + (j - 2) % 4
        origin = int(j == 1 or j >= 6)
        ioi = np.diff(g)
        result.append(
            [
                origin,
                *np.eye(5)[kind],
                np.log(period(g)),
                len(g) / 30,
                np.std(np.log(ioi)),
                np.median(np.abs(ioi - period(g))),
                *(f1(g, v) for v in native),
                *shared,
            ]
        )
    return np.array(result)


def nearest(g, p):
    j = np.clip(np.searchsorted(g, p), 1, len(g) - 1)
    error = np.minimum(np.abs(p - g[j]), np.abs(p - g[j - 1]))
    return error, g[j] - g[j - 1]


def signals(g, seq):
    # Vectorize over trial taps. NaNs mark padding only.
    err, t = nearest(g, seq)
    mask = np.isfinite(seq)
    phase = np.exp(-0.5 * (err / 0.07) ** 2)
    relative = np.exp(-0.5 * (err / t / 0.14) ** 2)
    intervals = np.diff(seq, axis=1)
    ratio = np.log2(np.maximum(intervals, 1e-8) / t[:, 1:])
    rate = np.exp(-0.5 * (ratio / 0.20) ** 2)
    first = np.zeros((len(seq), 1))
    rate = np.column_stack([first, rate])
    vals = []
    for name in TAKES:
        prefix = mask.copy()
        if name != "full":
            prefix &= seq < 15
        if name.startswith("warm"):
            prefix &= seq >= 10
        ordinal = prefix.cumsum(1)
        if name[:-1] in ("cold", "warm"):
            prefix &= ordinal <= int(name[-1])

        def mean(v, m):
            return np.where(m, v, 0).sum(1) / np.maximum(m.sum(1), 1)

        p = mean(phase, prefix)
        q = mean(relative, prefix)
        tempo = mean(rate, prefix & (ordinal > 1))
        vals.append(np.column_stack([p, q, tempo, p * tempo]))
    return np.stack(vals, 1)


def prepare(root, output):
    info, seqs, panels, auto = read(root)
    ids = sorted(panels)
    uid = {name: i for i, name in enumerate(ids)}
    accepted = sorted(set(auto[0]) & set(auto[1]))
    assert len(accepted) == 198
    result = defaultdict(list)
    clocks = defaultdict(list)
    for stem, people in sorted(seqs.items()):
        matched = stem in accepted
        pair = [d[stem] for d in auto] if matched else []
        if matched:
            index = accepted.index(stem)
            candidates = grids(*pair)
            assert min(map(len, candidates)) >= 2
            later = [region(b, 15, 30).tolist() for b in candidates]
            result["features"].append(grid_features(candidates))
            result["disagreement"].append(f1(*pair))
            result["periods"].append([period(b) for b in candidates])
            result["source"].append(info[stem])
            result["stem"].append(stem)
            seq = np.full((len(people), max(map(len, people.values()))), np.nan)
        for j, (pid, t) in enumerate(sorted(people.items())):
            truth = region(t, 15, 30)
            clocks["person"].append(uid[pid])
            clocks["source"].append(info[stem])
            clocks["stem"].append(stem)
            clocks["reference_period"].append(period(truth))
            clocks["auto_period"].append(
                [period(b) for b in pair] if matched else [np.nan] * 2
            )
            elapsed = []
            estimated = []
            for start in (0, 10):
                sub = t[t >= start]
                for n in K:
                    elapsed.append(sub[n - 1] - start if len(sub) >= n else np.inf)
                    estimated.append(period(sub[:n]) if len(sub) >= n else np.nan)
            clocks["elapsed"].append(elapsed)
            clocks["estimates"].append(estimated)
            if matched:
                result["person"].append(uid[pid])
                result["song"].append(index)
                result["elapsed"].append(
                    [*elapsed[:3], *elapsed[4:7], elapsed[0], elapsed[0]]
                )
                result["utility"].append([f1(x, truth.tolist()) for x in later])
                seq[j, : len(t)] = t
        if matched:
            result["signals"].append(
                np.stack([signals(g, seq) for g in candidates], 2).astype(np.float32)
            )
    result["signals"] = np.concatenate(result["signals"])
    result["panels"] = [panels[i] for i in ids]
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "data.npz", **result)
    np.savez_compressed(output / "clocks.npz", **clocks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("GlobalTap-main/data"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    prepare(args.data, args.out)
