"""Score requested camera motion without reading human preference labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import ALIGN, PATH, RAW, command, process

TOKENS = (
    "right",
    "left",
    "forward",
    "backward",
    "camera_r",
    "camera_l",
    "camera_up",
    "camera_down",
)
REFERENCE = {
    "turn_right": "camera_r",
    "turn_left": "camera_l",
    "tilt_up": "camera_up",
    "tilt_down": "camera_down",
}


def read(path):
    with path.open() as f:
        return [json.loads(l) for l in f]


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    tmp.replace(path)


def col(x, key):
    return x[..., RAW.index(key)]


def hard(x):
    """Fixed heuristic: dominant linear/expansion axis, then rotation residual."""
    speed = col(x, "speed")
    axes = np.stack(
        [-col(x, "affine_dx"), 0.55 * col(x, "expansion"), col(x, "affine_dy")], -1
    )
    j = np.abs(axes).argmax(-1)
    best = np.take_along_axis(axes, j[..., None], axis=-1)[..., 0]
    family = np.array([0, 1, 3])[j]
    pure = col(x, "yaw_residual") < 0.30 * (speed + 0.001)
    family = np.where((family == 0) & pure, 2, family)
    return (family * 2 + (best < 0)).astype(int)


def descriptor(x):
    vel = col(x, "speed") + 0.01
    g = [
        "affine_dx",
        "affine_dy",
        "expansion",
        "projective_qx",
        "projective_qy",
        "dx_sd",
        "dy_sd",
        "parallax_x",
        "parallax_y",
        "affine_residual",
        "yaw_residual",
    ]
    scale = np.array([1, 1, 0.55, 0.4, 0.4, 1, 1, 1, 1, 1, 1])
    return (np.stack([col(x, k) / vel for k in g], -1) * scale).clip(-2, 2)


def kernel(x, y):
    dist = np.sum(x * x, 1)[:, None] + np.sum(y * y, 1)[None, :] - 2 * (x @ y.T)
    return np.exp(-dist.clip(0) * 0.5)


def classify(source, truth, target):
    # Kernel ridge on dimensionless flow shape, no fitted scale or per-scene parameters.
    spec = descriptor(source)
    weight = np.linalg.solve(
        kernel(spec, spec) + 0.1 * np.eye(len(source)), np.eye(8)[truth]
    )
    blocks = []
    for x in np.array_split(target, max(1, len(target) // 512)):
        y = (kernel(descriptor(x), spec) @ weight).clip(0)
        # Normalize nonnegative scores. These are not probability-calibrated.
        blocks.append((y + 0.001) / (y.sum(axis=1, keepdims=True) + 0.008))
    return np.concatenate(blocks)


def report(truth, output):
    matrix = np.zeros((8, 8), int)
    np.add.at(matrix, (truth, output), 1)
    denom = matrix.sum(1)
    # Merge same-direction horizontal strafe and yaw.
    coarse = np.array([0, 1, 2, 3, 0, 1, 4, 5])
    return {
        "n": len(truth),
        "correct": int(np.trace(matrix)),
        "accuracy": float(np.mean(truth == output)),
        "balanced_accuracy": float(
            np.mean(matrix.diagonal()[denom > 0] / denom[denom > 0])
        ),
        "coarse_accuracy": float(np.mean(coarse[truth] == coarse[output])),
        "confusion": matrix.tolist(),
    }


def references(root):
    manifest = json.loads((root / "manifest.json").read_text())
    values = []
    classes = []
    scenes = []
    info = []
    for rec in manifest:
        if rec.get("kind", "reference") != "reference":
            continue
        action = REFERENCE.get(rec["action"], rec["action"])
        cls = TOKENS.index(action)
        series = process((rec["id"], "reference", root / rec["path"], [action] * 4))
        values.append(series["features"])
        classes.append(cls)
        scenes.append(rec["scene"])
        info.append((rec["id"], rec["scene"], action))
    assert len(values) > 0
    return np.array(values), np.array(classes), np.array(scenes), info


def series_motion(x):
    # Instantaneous observable translation, divergence and vertical motion.
    return np.stack(
        [-col(x, "affine_dx"), 0.55 * col(x, "expansion"), col(x, "affine_dy")], -1
    )


def temporal(vel, req):
    desired = np.column_stack([req[:, 0] + req[:, 2], req[:, 1], req[:, 3]])
    # Each clip's speed scale cancels under a global normalized inner product.
    score = lambda v, c: float(
        np.sum(v * c) / (np.linalg.norm(v) * np.linalg.norm(c) + 1e-8)
    )
    exact = score(vel, desired)
    delay = [score(vel[i:], desired[: len(vel) - i]) for i in range(1, 3)]
    leading = [score(vel[:-i], desired[i:]) for i in range(1, 3)]
    return {
        "sequence_cosine": exact,
        "sequence_centered_cosine": score(vel - vel.mean(0), desired - desired.mean(0)),
        "sequence_lag1": delay[0],
        "sequence_lead1": leading[0],
        "sequence_best_lag": max([exact] + delay + leading),
        "sequence_time_advantage": exact
        - score(vel, np.roll(desired, len(desired) // 2, axis=0)),
    }


def uncertainty(values, groups):
    # Bootstrap whole source families, preserving both candidates and all slots.
    _, idx = np.unique(groups, return_inverse=True)
    totals = np.bincount(idx, weights=values)
    sizes = np.bincount(idx)
    rng = np.random.default_rng(312)
    block = rng.integers(len(totals), size=(3000, len(totals)))
    samples = totals[block].sum(1) / sizes[block].sum(1)
    return {
        "families": len(totals),
        "estimate": float(values.mean()),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=PATH / "worldreward")
    cli.add_argument("--controls", type=Path, default=PATH / "controls")
    cli.add_argument("--out", type=Path, default=PATH / "flow")
    opt = cli.parse_args()
    meta = {r["pair_id"]: r["actions"] for r in read(opt.root / "manifest.jsonl")}
    rows = read(opt.out / "slots.jsonl")
    assert {(r["pair_id"], r["side"]) for r in rows} == {
        (k, j) for k in meta for j in ("left", "right")
    }
    x = np.array([r["features"] for r in rows])
    assert x.shape == (2 * len(meta), 23, len(RAW))
    assert np.isfinite(x).all()
    a = np.array([meta[r["pair_id"]] for r in rows])
    pure = np.isin(a, TOKENS)
    eligible = pure[:, 0] & np.all(a[:, :4] == a[:, [0]], axis=1)
    truth = np.array([TOKENS.index(v) for v in a[pure]])
    t32 = np.array([TOKENS.index(v) for v in a[eligible, 0]])
    fixed = hard(x)
    start = hard(x[:, :4].mean(1))
    result = {
        "class_order": TOKENS,
        "pairs": len(meta),
        "slot_features": len(RAW),
        "slots": int(pure.size),
        "fewer_than_four_tracks": int(np.sum(2 * col(x, "tracked") < 4)),
        "retention_quantiles": np.quantile(
            col(x, "retention"), [0.1, 0.5, 0.9]
        ).tolist(),
        "generated_pure_slots_heuristic": report(truth, fixed[pure]),
        "generated_first32_heuristic": report(t32, start[eligible]),
    }
    result["prefix_horizons"] = {}
    for slots in (1, 2, 3, 4):
        labels = hard(x[eligible, :slots].mean(1))
        result["prefix_horizons"][str(8 * slots)] = report(t32, labels)
    changed = pure[:, 1:-1] & (a[:, 1:-1] != a[:, :-2]) & (a[:, 1:-1] == a[:, 2:])
    guessed = np.array(TOKENS)[fixed]
    result["switched_then_sustained"] = {"n": int(changed.sum())}
    for label, guess in [("initial", guessed[:, 1:-1]), ("following", guessed[:, 2:])]:
        result["switched_then_sustained"][label] = float(
            (guess[changed] == a[:, 1:-1][changed]).mean()
        )
    scores = None
    if (opt.controls / "manifest.json").exists():
        ref, label, scene, info = references(opt.controls)
        controls = {
            "clips": len(label),
            "scenes": len(set(scene)),
            "heuristic": report(label, hard(ref.mean(1))),
        }
        # Freeze calibration on the first six scenes available. Scenes added
        # after development are an independent procedural validation set.
        calibration_names = (
            "atlas_room",
            "citrus_arcade",
            "fern_house",
            "kiln_workshop",
            "tidal_quay",
            "winter_post",
        )
        train = np.isin(scene, calibration_names)
        assert train.sum() == 48 and set(scene[train]) == set(calibration_names)
        controls["calibration_scenes"] = list(calibration_names)
        baseline = ref[train].reshape(-1, len(RAW))
        true = np.repeat(label[train], 4)
        groups = np.repeat(scene[train], 4)
        oof = np.full((len(baseline), 8), np.nan)
        if len(set(groups)) > 1:
            for g in sorted(set(groups)):
                tr = groups != g
                oof[~tr] = classify(baseline[tr], true[tr], baseline[~tr])
            controls["leave_scene_out_slots"] = report(true, oof.argmax(-1))
            controls["leave_scene_out_clips"] = report(
                label[train], oof.reshape(-1, 4, 8).mean(1).argmax(-1)
            )
        if (~train).any():
            remaining = ref[~train].reshape(-1, len(RAW))
            prediction = classify(baseline, true, remaining).reshape(-1, 4, 8)
            controls["later_scenes"] = sorted(set(scene[~train]))
            controls["later_fixed"] = report(label[~train], hard(ref[~train].mean(1)))
            controls["later_kernel"] = report(
                label[~train], prediction.mean(1).argmax(-1)
            )
        result["controls"] = controls
        scores = classify(baseline, true, x.reshape(-1, len(RAW))).reshape(
            len(rows), 23, 8
        )
        result["generated_pure_slots_from_controls"] = report(
            truth, scores.argmax(-1)[pure]
        )
        result["generated_first32_from_controls"] = report(
            t32, scores[:, :4].mean(1).argmax(-1)[eligible]
        )
        crows = [
            {"clip_id": k, "scene": s, "command": c, "features": r.tolist()}
            for (k, s, c), r in zip(info, ref)
        ]
        write(opt.out / "controls.jsonl", crows)
    groups = opt.root / "scene_groups.jsonl"
    if groups.exists():
        lookup_group = {r["pair_id"]: r["group_id"] for r in read(groups)}
        family = np.array([lookup_group[r["pair_id"]] for r in rows])
        hit = (t32 == start[eligible]).astype(float)
        expected = a[:, 1:-1][changed]
        improved = (guessed[:, 2:][changed] == expected).astype(float) - (
            guessed[:, 1:-1][changed] == expected
        )
        ids = np.repeat(family, changed.sum(axis=1))
        result["clustered"] = {
            "first32": uncertainty(hit, family[eligible]),
            "first_to_second_switch_slot": uncertainty(improved, ids),
        }
        if scores is not None:
            acc = (scores[eligible, :4].mean(1).argmax(-1) == t32).astype(float)
            result["clustered"]["reference_minus_fixed"] = uncertainty(
                acc - hit, family[eligible]
            )
    classvec = np.array([command(c) for c in TOKENS])
    outputs = []
    first = []
    lookup = {}
    for i, r in enumerate(rows):
        key, side = r["pair_id"], r["side"]
        raw = x[i]
        cmds = np.array([command(token) for token in a[i]])
        match = cmds @ classvec.T
        fc = np.array(r["alignment"])[:, ALIGN.index("field_cosine")]
        speed = col(raw, "speed")
        score = temporal(series_motion(raw), cmds)
        score.update(
            flow_cosine=fc.mean(),
            moving_alignment=np.mean(fc * speed / (speed + 0.05)),
            speed_only=speed.mean(),
            heuristic_fraction=np.mean(match[np.arange(23), fixed[i]] > 0),
        )
        after_switch = a[i, 1:] != a[i, :-1]
        score["alignment_switch"] = (
            fc[1:][after_switch].mean() if after_switch.any() else fc.mean()
        )
        score["alignment_sustain"] = (
            fc[1:][~after_switch].mean() if (~after_switch).any() else fc.mean()
        )
        if scores is not None:
            score.update(
                reference_match_mass=np.mean(np.sum(scores[i] * (match > 0), axis=1)),
                reference_signed=np.mean(np.sum(scores[i] * match, axis=1)),
            )
        if eligible[i]:
            line = {
                "pair_id": key,
                "side": side,
                "requested": a[i, 0],
                "heuristic": TOKENS[start[i]],
            }
            if scores is not None:
                response = scores[i, :4].mean(0)
                line.update(
                    reference_action=TOKENS[response.argmax()],
                    reference_mass=response.tolist(),
                )
            first.append(line)
        lookup[key, side] = score
        outputs.append({"pair_id": key, "side": side, "features": score})
    margins = []
    for key in meta:
        left, right = lookup[key, "left"], lookup[key, "right"]
        margins.append(
            {"pair_id": key, "left_minus_right": {k: left[k] - right[k] for k in left}}
        )
    write(opt.out / "baselines.jsonl", outputs)
    write(opt.out / "initial.jsonl", first)
    write(opt.out / "margins.jsonl", margins)
    (opt.out / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, m in result.items():
        if isinstance(m, dict) and "correct" in m:
            print(name, m["correct"], m["n"], round(m["accuracy"], 3))
        elif name == "controls":
            print("controls", m["scenes"], "scenes", m["clips"], "clips")


if __name__ == "__main__":
    main()
