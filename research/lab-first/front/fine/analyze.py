"""Reproduce the comparisons directly from measurements.npz."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

OFFSETS = (-9, -3, -1, 1, 3, 9)
CONTEXT = np.arange(4) * 9


def wrap(a):
    return (a + 180) % 360 - 180


def source_yaws(data):
    # Columns in CanoVerse space corresponding to quarter-turn corrections.
    axes = np.array([[0, 0, 1], [-1, 0, 0], [0, 0, -1], [1, 0, 0]])
    vectors = data["transforms"] @ axes.T
    yaws = np.degrees(np.arctan2(-vectors[:, 2], vectors[:, 0]))
    closest = vectors[:, 0].argmax(axis=1)
    corrected, correction = [], []
    for i, category in enumerate(data["category"]):
        other = data["category"] == category
        other[i] = False
        vote = np.bincount(closest[other], minlength=4).argmax()
        corrected.append(yaws[i, vote])
        correction.append(vote)
    return yaws[:, 0], np.array(corrected), np.array(correction)


def proposals(p, ring):
    """Four-view semantic MAP and best reflection axis within 45 degrees."""
    if not np.isfinite(p[CONTEXT]).all():
        return None
    look = 10 * CONTEXT[:, None] - np.arange(360)
    logp = np.log(np.maximum(p, 1e-20))
    ll = [logp[CONTEXT[:, None], sign * look % 360].sum(axis=0) for sign in [-1, 1]]
    phase = int(np.argmax(ll) % 360)
    semantic = int(np.round(phase / 10)) % 36
    eligible = np.flatnonzero(abs(wrap(10 * np.arange(36) - phase)) <= 45)
    # Break ties by favoring the semantic proposal.
    eligible = sorted(eligible, key=lambda k: abs(wrap(10 * k - phase)))
    geometric = int(max(eligible, key=lambda k: ring[2 * k % 36]))
    return semantic, geometric, phase


def likelihood(p, separations):
    # Integrate over uniformly unknown phase and unknown direction.
    u = np.arange(-5, 6)
    weights = np.where(abs(u) == 5, 0.5, 1.0)
    shifted = sum(p[:, (u + d) % 360] + p[:, (u - d) % 360] for d in separations)
    return (weights * p[:, u % 360] * shifted[::-1]).sum(axis=1)


def choose(data, i, idx, p, context, controlled):
    # Input idx gathers only the two displayed feature vectors for the direct rules.
    pred = {}
    for feature in ["silhouette", "gray", "lines"]:
        pred[feature] = int(data[feature][i, idx].argmax())
    pred["geometry_vote"] = int(sum(pred.values()) >= 2)
    pred["extra_ring"] = int(data["ring"][i, 2 * idx % 36].argmax())
    if context:
        pred["extra_context"] = int(np.abs(wrap(10 * idx - context[2])).argmin())
        pred["extra_geometry_context"] = int(
            np.abs(wrap(10 * (idx - context[1]))).argmin()
        )
    if np.isfinite(p).all():
        pred["v2_front"] = int(p[:, np.arange(-5, 6) % 360].sum(axis=1).argmax())
        pred["v2_mode"] = int(np.abs(wrap(p.argmax(axis=1))).argmin())
        if controlled:
            gap = abs(wrap(int(10 * np.diff(idx)[0])))
            pred["v2_pair_gap"] = int(likelihood(p, [gap]).argmax())
            pred["v2_pair"] = int(likelihood(p, [10, 30, 90]).argmax())
            specialist = pred["v2_pair"]
        else:
            specialist = pred["v2_front"]
        pred["majority"] = int(specialist + pred["silhouette"] + pred["lines"] >= 2)
        pred["majority_mode"] = int(
            pred["v2_mode"] + pred["silhouette"] + pred["lines"] >= 2
        )
    return pred


def observations(data, center_on_cano=False):
    raw, calibrated, correction = source_yaws(data)
    phases = data["phase"]
    if center_on_cano:
        phases = phases - calibrated
        raw = calibrated = -calibrated
    ups = np.degrees(np.arccos(np.clip(data["transforms"][:, 1, 1], -1, 1)))
    rng = np.random.default_rng(1081)
    n = len(data["id"])
    # First position wins exactly half the trials for each gap and each signed side.
    swap = np.array([rng.permutation(n) % 2 for _ in range(7)]).T
    rows, natural = [], []
    for i, code in enumerate(data["id"]):
        phase = phases[i]
        nearest = int(np.round(-phase / 10)) % 36
        scores = expit(data["logits"][i].astype(float))
        p = scores / scores.sum(axis=1, keepdims=True)
        context = proposals(p, data["ring"][i])
        candidates = [(nearest, (nearest + offset) % 36) for offset in OFFSETS]
        if context:
            a, b, th = context
            natural.append(
                {
                    "id": str(code),
                    "semantic": a,
                    "geometric": b,
                    "estimate": th,
                    "yaw_sem": float(wrap(phase + 10 * a)),
                    "yaw_geo": float(wrap(phase + 10 * b)),
                }
            )
            if a != b:
                candidates.append((a, b))
        strict = (
            abs(calibrated[i]) <= 5.0001
            and ups[i] <= 10.0001
            and data["registration_error"][i] < 0.01
        )
        for k, pair in enumerate(candidates):
            idx = np.array(pair if swap[i, k] == 0 else pair[::-1])
            controlled = k < 6
            yaw = wrap(phase + 10 * idx)
            key = int(abs(yaw).argmin())
            raw_key = int(np.abs(wrap(yaw - raw[i])).argmin())
            calibrated_key = int(np.abs(wrap(yaw - calibrated[i])).argmin())
            pred = choose(data, i, idx, p[idx], context, controlled)
            if not controlled:
                pred.update(
                    always_semantic=int(swap[i, k]), always_geometry=int(1 - swap[i, k])
                )
            rows.append(
                {
                    "id": str(code),
                    "category": str(data["category"][i]),
                    "condition": str(abs(OFFSETS[k]) * 10) if controlled else "natural",
                    "views": idx.tolist(),
                    "yaw": yaw.tolist(),
                    "key": key,
                    "raw_key": raw_key,
                    "calibrated_key": calibrated_key,
                    "calibrated_yaw": float(calibrated[i]),
                    "correction": int(correction[i]),
                    "strict": bool(strict),
                    "predictions": pred,
                }
            )
    return rows, natural


def bootstrap(correct, objects):
    keys, indices = np.unique(objects, return_inverse=True)
    n = len(keys)
    count = np.bincount(indices)
    totals = np.bincount(indices, weights=correct)
    rng = np.random.default_rng(982)
    sample = rng.integers(n, size=(5000, n))
    fractions = totals[sample].sum(axis=1) / count[sample].sum(axis=1)
    return np.round(np.quantile(fractions, [0.025, 0.975]), 4).tolist()


def count(rows):
    return {
        "trials": len(rows),
        "objects": len({r["id"] for r in rows}),
        "agree_raw": sum(r["raw_key"] == r["key"] for r in rows),
        "agree_calibrated": sum(r["calibrated_key"] == r["key"] for r in rows),
        "strict": sum(r["strict"] for r in rows),
        "both_acceptable": sum(max(abs(v) for v in r["yaw"]) <= 10 for r in rows),
    }


def evaluate(rows, name):
    candidates = [r for r in rows if name in r["predictions"]]
    failures = [r for r in candidates if r["predictions"][name] != r["key"]]
    correct = np.array([r["predictions"][name] == r["key"] for r in candidates])
    agree = np.array([r["calibrated_key"] == r["key"] for r in candidates])
    strict = np.array([r["strict"] for r in candidates])
    error = np.array([abs(r["yaw"][r["predictions"][name]]) for r in candidates])
    best = np.array([min(abs(x) for x in r["yaw"]) for r in candidates])
    chosen = np.array([r["predictions"][name] for r in candidates])
    secondary_key = np.array([r["calibrated_key"] for r in candidates])
    ids = np.array([r["id"] for r in candidates])
    return {
        "n": len(candidates),
        "correct": int(correct.sum()),
        "accuracy": round(correct.mean(), 4),
        "ci": bootstrap(correct, ids),
        "mean_error": round(error.mean(), 3),
        "acceptable": int(np.sum(error <= 10)),
        "supported_recoverable": int(((best <= 10) & (error > 10) & agree).sum()),
        "assessed_to_cano": int((chosen == secondary_key).sum()),
        "agree_subset": [int(correct[agree].sum()), int(agree.sum())],
        "strict_subset": [int(correct[strict].sum()), int(strict.sum())],
        "failures": count(failures),
    }


def report(data, rows, natural):
    raw, calibrated, _ = source_yaws(data)
    cutoff = [1, 5, 10, 30, 45]
    summary = {
        "objects": len(raw),
        "native_axis_within_0p01": int(np.sum(data["native_axis_error"] < 0.01)),
        "cutoff_deg": cutoff,
        "raw_counts": [int(np.sum(abs(raw) <= k + 0.0001)) for k in cutoff],
        "calibrated_counts": [
            int(np.sum(abs(calibrated) <= k + 0.0001)) for k in cutoff
        ],
    }
    if natural:
        yaw = np.array([[r["yaw_sem"], r["yaw_geo"]] for r in natural])
        gaps = abs(wrap(yaw[:, 0] - yaw[:, 1])).round().astype(int)
        summary["proposal_counts"] = {
            int(k): int(np.sum(gaps == k)) for k in sorted(set(gaps))
        }
        error = abs(yaw)
        best = error.min(axis=1)
        summary["angles"] = {}
        opposite = np.minimum(abs(wrap(yaw[:, 1] + 180)), best)
        for name, values in [
            ("semantic", error[:, 0]),
            ("geometric", error[:, 1]),
            ("best", best),
            ("best_with_opposite", opposite),
        ]:
            summary["angles"][name] = {
                "mean": round(values.mean(), 3),
                "median": round(np.median(values), 3),
                "within10": int(np.sum(values <= 10)),
            }
    groups = {}
    for condition in ["10", "30", "90", "natural"]:
        block = [r for r in rows if r["condition"] == condition]
        if not block:
            continue
        names = sorted(set().union(*(r["predictions"] for r in block)))
        methods = {name: evaluate(block, name) for name in names}
        groups[condition] = {"sample": count(block), "methods": methods}
        print(condition, count(block))
        print(
            " ".join(f"{name} {s['correct']}/{s['n']}" for name, s in methods.items())
        )
    return {"summary": summary, "conditions": groups}


def main():
    data = dict(np.load("measurements.npz"))
    rows, natural = observations(data)
    output = report(data, rows, natural)
    print(output["summary"])
    Path("results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    Path("proposals.json").write_text(json.dumps(natural, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
