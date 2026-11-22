"""Reproduce aggregate heading-judgment results from four external study archives."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
SOURCE_HASHES = {
    "Behavioural.tar": "cb3bdfc2ae8ba2e9a7bb28bfa916f560ad06242a4ffa9c307f82a999f8a79f34",
    "nyu.zip": "3dbde4a37a45f1587bfcfb91ac71788859ccebabe1c5883f0a8f5562d592b1a0",
    "raw.zip": "59e8f6ac15a90340d070d30d41a77726a66bc339ae03dfa2d618c1d342443902",
    "videos_exp.zip": "f792bef4a778d587791712dfac13b3a2f497f2f077c5da74b341a57b5b76522c",
}


def short_motion(source):
    """Count sign agreement on all nonzero headings, including the first demo row."""
    totals = defaultdict(lambda: {"recorded": 0, "nonzero_heading": 0, "correct": 0})
    with tarfile.open(source / "Behavioural.tar") as archive:
        for name in archive.getnames():
            m = re.search(r"Exp1A/Raw_data/.*_(demo1|exp1)\.csv$", name)
            if not m:
                continue
            phase = m.group(1)
            first = True
            for row in csv.reader(io.TextIOWrapper(archive.extractfile(name))):
                if not row or row[0] != "trial":
                    continue
                assert row[4] == "heading" and row[6] == "report"
                heading, response = float(row[5]), float(row[7])
                phases = [phase]
                if first and phase == "demo1":
                    phases.append("demo1_first")
                first = False
                for stage in phases:
                    totals[stage]["recorded"] += 1
                    totals[stage]["nonzero_heading"] += int(heading != 0)
                    totals[stage]["correct"] += int(response * heading > 0)
    sample = totals["demo1_first"]
    assert sample["recorded"] == 40
    interval = binomtest(sample["correct"], sample["nonzero_heading"]).proportion_ci(
        method="wilson"
    )
    sample["wilson_95"] = list(interval)
    return dict(totals)


def vote_pmf(probabilities, n):
    """Probability of 0..n correct votes from distinct, uniformly drawn observers."""
    counts = np.zeros((n + 1, n + 1))
    counts[0, 0] = 1
    for i, q in enumerate(probabilities):
        for j in reversed(range(1, min(n, i + 1) + 1)):
            counts[j] += counts[j - 1] * (1 - q)
            counts[j, 1:] += counts[j - 1, :-1] * q
    return counts[n] / counts[n].sum()


def compare_ranking(rates, priors, pairs, blocks, seed):
    """Select one of each pair using a prior plus 0, 1 or 3 reports per candidate."""
    viewers = rates.shape[1]
    cluster, index = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(seed)

    def weights(size):
        return rng.multinomial(size, np.full(size, 1 / size), size=5000)

    by_block = weights(len(cluster))[:, index]
    by_viewer = weights(viewers)
    ranking = {}
    baseline = None
    for n in (0, 1, 3):
        result = np.empty((len(pairs), viewers))
        for v in range(viewers):
            votes = [vote_pmf(np.delete(r, v), n) for r in rates]
            estimates = (10 * priors[:, v, None] + np.arange(n + 1)) / (10 + n)
            for j, (a, b) in enumerate(pairs):
                win = (np.sign(estimates[a, :, None] - estimates[b, None, :]) + 1) / 2
                choose_a = votes[a] @ win @ votes[b]
                result[j, v] = rates[b, v] + choose_a * (rates[a, v] - rates[b, v])
        if baseline is None:
            baseline = result
        difference = result - baseline
        values = np.sum((by_block @ difference) * by_viewer, axis=1) / (
            by_block.sum(1) * viewers
        )
        ranking[str(n)] = {
            "accuracy": result.mean(),
            "gain": difference.mean(),
            "ci95": np.percentile(values, [2.5, 97.5]).tolist(),
        }
    return ranking


def nyu_trials(source):
    table = defaultdict(lambda: np.zeros((2, 5, 2), dtype=int))
    with zipfile.ZipFile(source / "nyu.zip") as archive:
        for file in archive.namelist():
            match = re.search(
                r"/main_experiments/(pm_first|tvpm)/O([1-5])/stimValforStan.mat$", file
            )
            if not match:
                continue
            m = int(match.group(1) == "tvpm")
            person = int(match.group(2)) - 1
            h = loadmat(io.BytesIO(archive.read(file)))["sortedHeading"]
            r = loadmat(
                io.BytesIO(archive.read(file.replace("stimValforStan", "respforStan")))
            )["sortedResponses"]
            assert h.shape == r.shape and h.shape[0] == 5
            for yaw, headings, responses in zip(
                [2, 0.8, 0, -0.8, -2], h, r, strict=True
            ):
                keep = np.isfinite(headings) & np.isfinite(responses) & (headings != 0)
                for x, y in zip(headings[keep], responses[keep], strict=True):
                    assert y in (0, 1)
                    table[x, yaw][m, person, 0] += 1
                    table[x, yaw][m, person, 1] += int(y == (x > 0))
    return table


def design(h, yaw, mode):
    index = [-2, -0.8, 0, 0.8, 2].index(np.sign(h) * yaw) + 5 * mode
    row = np.zeros(20)
    row[index] = 1
    row[10 + index] = abs(h)
    return row


def psychometric(x, totals, hits):
    def objective(beta):
        z = x @ beta
        loss = totals @ np.logaddexp(0, z) - hits @ z + 0.5 * (beta @ beta)
        gradient = x.T @ (totals * expit(z) - hits) + beta
        return loss, gradient

    solution = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise ValueError(solution.message)
    return solution.x


def nyu(source):
    table = nyu_trials(source)
    all_settings = list(table)
    counts = np.array(list(table.values())).reshape(-1, 5, 2)
    features = np.stack(
        [design(h, yaw, m) for h, yaw in all_settings for m in range(2)]
    )
    amplitudes = np.repeat([abs(h) for h, _ in all_settings], 2)
    settings = sorted(k for k, v in table.items() if np.all(v[:, :, 0]))
    sample = np.array([table[k] for k in settings])
    acc = sample[..., 1] / sample[..., 0]
    both_modes = acc.reshape(-1, 5)
    priors = np.empty_like(both_modes)
    groups = np.array([abs(h) for h, _ in settings])
    test_features = np.stack(
        [design(h, yaw, m) for h, yaw in settings for m in range(2)]
    )
    for v in range(5):
        total, hits = np.delete(counts, v, axis=1).sum(1).T
        for amplitude in np.unique(groups):
            train = (amplitudes != amplitude) & (total > 0)
            test = np.repeat(groups == amplitude, 2)
            beta = psychometric(features[train], total[train], hits[train])
            priors[test, v] = expit(test_features[test] @ beta)
    pairs = [(i, i + 1) for i in range(0, len(both_modes), 2)]
    result = {
        "observers": 5,
        "settings": len(settings),
        "responses": int(sample[..., 0].sum()),
        "always_evolving": acc[:, 1].mean(),
    }
    sign = np.array([np.sign(h * yaw) for h, yaw in settings])
    for label, direction in [("opposing", -1), ("zero_yaw", 0), ("aligned", 1)]:
        subset = acc[sign == direction]
        result[label] = {
            "settings": len(subset),
            "constant": subset[:, 0].mean(),
            "evolving": subset[:, 1].mean(),
        }
    result["ranking"] = compare_ranking(both_modes, priors, pairs, groups, 711)
    return result


def motion_features(file):
    """Features from the representative render in the 3 s and 5 s prefixes."""
    video = cv2.VideoCapture(str(file))
    features = {}
    before = None
    stats = []
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 30
        for t in range(151):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Truncated movie {file}")
            if t % 3:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(gray, (200, 112), interpolation=cv2.INTER_AREA)
            if before is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    before, frame, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )[62:104, 8:-8]
                x, y = flow[:, :, 0], flow[:, :, 1]
                curl = np.gradient(y, axis=1) - np.gradient(x, axis=0)
                stats.append([x.mean(), y.mean(), curl.mean(), np.hypot(x, y).mean()])
            before = frame
            if t in (90, 150):
                features[t // 30] = [
                    *np.mean(stats, axis=0),
                    *np.mean(stats[-10:], axis=0),
                ]
    finally:
        video.release()
    return features


def wheel_inputs(source):
    cv2.setNumThreads(1)
    with (
        zipfile.ZipFile(source / "videos_exp.zip") as archive,
        tempfile.TemporaryDirectory() as directory,
    ):
        config = csv.DictReader(
            io.TextIOWrapper(archive.open("videos_exp/path_conditions_15x3trials.csv"))
        )
        metadata = {int(r["trial"]): r for r in config if float(r["heading"])}
        assert len(metadata) == 30
        features = {}
        file = Path(directory) / "clip.mp4"
        for idx in metadata:
            file.write_bytes(archive.read(f"videos_exp/run_with_dot/trial_{idx}.mp4"))
            features[idx] = motion_features(file)
    response = defaultdict(list)
    with zipfile.ZipFile(source / "raw.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("raw/") or not name.endswith(".csv"):
                continue
            viewer = Path(name).stem.split("_")[0]
            raw = np.loadtxt(
                io.BytesIO(archive.read(name)),
                delimiter=",",
                skiprows=1,
                usecols=(0, 1, 4),
            )
            for idx in metadata:
                samples = raw[raw[:, 0] == idx]
                angles = samples[:, 2].copy()
                angles[:10] = angles[9]
                angles = np.rad2deg(np.unwrap(np.deg2rad(angles - angles[9])))
                at = [np.argmin(abs(samples[:, 1] - s)) for s in (1, 2, 3, 5, 8)]
                response[idx, viewer].append(angles[at])
    return metadata, features, response


def ridge(x, y, test):
    sd = x.std(0)
    sd[sd < 1e-9] = 1
    mean = x.mean(0)
    z = (x - mean) / sd
    beta = np.linalg.solve(z.T @ z + 2 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return np.clip(y.mean() + (test - mean) / sd @ beta, 0, 1)


def wheel(source):
    meta, features, response = wheel_inputs(source)
    conditions = sorted(meta)
    viewers = sorted({v for _, v in response})
    angle = np.array([[response[i, v] for v in viewers] for i in conditions])
    assert angle.shape == (30, 12, 10, 5) and np.all(np.isfinite(angle))
    direction = np.sign([int(meta[i]["heading"]) for i in conditions])
    fix = np.array([int(meta[i]["look_at_x"]) for i in conditions])
    texture = np.array([int(meta[i]["texture"]) for i in conditions])
    outcomes = np.sign(angle) == -direction[:, None, None, None]
    pairs = [
        (a, b)
        for a, b in itertools.combinations(range(len(meta)), 2)
        if fix[a] == fix[b] and direction[a] == direction[b]
    ]
    discovery = np.random.default_rng(711).permutation(12)[:6]
    validation = np.setdiff1d(np.arange(12), discovery)
    with (HERE / "sheet_read.csv").open() as f:
        guess = {
            (int(r["seconds"]), int(r["condition"])): r["guess"] == "R"
            for r in csv.DictReader(f)
        }
    result = {}
    for t, sec in enumerate((1, 2, 3, 5, 8)):
        hit = outcomes[:, :, :, t]
        stats = {
            "n": hit.size,
            "correct": int(hit.sum()),
            "zero": int((angle[:, :, :, t] == 0).sum()),
        }
        result[str(sec)] = stats
        if sec not in (3, 5):
            continue
        human = hit.mean(2)
        flow = np.array([features[i][sec] for i in conditions], float)
        rel = fix * direction
        x = np.column_stack(
            [
                direction,
                fix,
                rel,
                texture == 1,
                texture == 2,
                (texture == 1) * rel,
                (texture == 2) * rel,
                flow,
                flow[:, 0] * direction,
                flow[:, 4] * direction,
            ]
        )
        model = np.empty(30, bool)
        prior = np.empty_like(human)
        for loc in np.unique(fix):
            train = fix != loc
            test = ~train
            pred = ridge(flow[train], direction[train] > 0, flow[test])
            model[test] = (pred > 0.5) == (direction[test] > 0)
            for v in range(12):
                y = np.delete(human[train], v, axis=1).mean(1)
                prior[test, v] = ridge(x[train], y, x[test])
        visual = np.array([guess[sec, i] for i in conditions]) == (direction > 0)
        easy = hit[:, discovery, :].sum((1, 2)) >= 48
        stats.update(
            {
                "sheet_correct": int(visual.sum()),
                "flow_correct": int(model.sum()),
                "discovery_easy_n": int(easy.sum()),
                "validation_accuracy": human[easy][:, validation].mean(),
                "easy_sheet_correct": int(visual[easy].sum()),
                "easy_flow_correct": int(model[easy].sum()),
            }
        )
        stats["ranking"] = compare_ranking(
            human, prior, pairs, [fix[a] for a, b in pairs], 188
        )
    return result


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 6) if isinstance(obj, float) else obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_dir", type=Path, help="directory with the four original archives"
    )
    args = parser.parse_args()
    for name, digest in SOURCE_HASHES.items():
        with (args.source_dir / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected source hash for {name}")
    result = {
        "short_translation": short_motion(args.source_dir),
        "heading_with_yaw": nyu(args.source_dir),
        "curved_paths": wheel(args.source_dir),
    }
    print(json.dumps(rounded(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
