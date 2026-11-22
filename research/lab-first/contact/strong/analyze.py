"""Compare independent RoMa transfers with CoTracker and a thumb annotation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from subset import ids


def read(source, filename, tracker):
    import compare

    roma = compare.rows(filename)
    tracks = compare.rows(source / "tracks.jsonl")
    assert set(roma) == set(tracks) and len(roma) == 123
    temporal = compare.rows(tracker) if tracker else None
    if temporal:
        assert set(temporal) == set(tracks)
    records = []
    for key in ids(source):
        path = source / "cache/gallery" / key / "manifest.json"
        manifest = json.loads(path.read_text())
        obs = manifest["anchors"][str(manifest["observation"])]
        end = manifest["anchors"][str(manifest["contact"])]
        truth, visible = compare.points(obs)
        terminal, terminal_visible = compare.points(end)
        size = np.array([manifest["width"], manifest["height"]])
        diag = np.linalg.norm(size)
        video = key.split("_")[0]
        fold = int(hashlib.sha256(("ego.374|" + video).encode()).hexdigest(), 16) % 5
        row = {
            "video": video,
            "fold": fold,
            "ids": key,
            "scale": size / diag,
            "visible": visible,
            "terminal_visible": terminal_visible,
            "truth": truth / diag,
            "terminal": terminal / diag,
            "box": np.array(obs["contact_obj_bbox"]["coords"]).reshape(4, 2) / diag,
            "confidence_roma": roma[key]["overlap"],
            "cotracker": np.array(tracks[key]["points"]["object"]) * size / diag,
            **{
                "roma_" + k: np.array(v) * size / diag
                for k, v in roma[key]["points"].items()
            },
        }
        if temporal:
            row["confidence_alltracker"] = temporal[key]["overlap"]
            row.update(
                {
                    "alltracker_" + k: np.array(v) * size / diag
                    for k, v in temporal[key]["points"].items()
                }
            )
        records.append(row)
    table = {k: np.array([r[k] for r in records]) for k in records[0]}
    assert len(set(table["video"])) == 119
    return table


def choose(predictions, truth, fold):
    result = np.empty_like(truth)
    names = []
    for f in range(5):
        train = fold != f

        def score(name, train=train):
            delta = np.linalg.norm(predictions[name][train] - truth[train], axis=1)
            return (delta <= 0.01).mean()

        best = max(predictions, key=score)
        names.append(best)
        result[~train] = predictions[best][~train]
    return result, names


def inside(points, corners):
    # Source quadrilateral can be in either orientation.
    delta = corners - corners.mean(axis=1, keepdims=True)
    theta = np.arctan2(delta[..., 1], delta[..., 0])
    corners = np.take_along_axis(corners, np.argsort(theta, axis=1)[..., None], axis=1)
    edge = np.roll(corners, -1, axis=1) - corners
    off = points[:, :, None, :] - corners[:, None, :, :]
    cross = edge[:, None, :, 0] * off[..., 1] - edge[:, None, :, 1] * off[..., 0]
    return (cross >= 0).all(axis=2)


def expanded(table, pairs):
    terminal = table["terminal"]
    pairs.update({k: v for k, v in table.items() if k.startswith("alltracker_")})
    for model in ["roma", "alltracker"]:
        predicted = pairs[model + "_backward"]
        confidence = table["confidence_" + model]
        weights = confidence.clip(1e-8)[:, :, None]
        motion = (weights * (predicted - terminal)).sum(1, keepdims=True) / weights.sum(
            1, keepdims=True
        )
        pairs[model + "_joint_shift"] = terminal + motion
    direct = pairs["roma_backward"]
    good = inside(direct, table["box"]) & (table["confidence_roma"] >= 0.5)
    pairs["box_confident"] = np.where(good[:, :, None], direct, pairs["cotracker"])
    pairs["three_trackers"] = np.median(
        [direct, pairs["alltracker_box_similarity"], pairs["cotracker"]], axis=0
    )


def automatic(table):
    pairs = {
        k: v for k, v in table.items() if k == "cotracker" or k.startswith("roma_")
    }
    pairing = ["roma_box_similarity", "roma_local_affine", "roma_backward", "cotracker"]
    pairs["median"] = np.median([pairs[k] for k in pairing], axis=0)
    if "alltracker_backward" in table:
        expanded(table, pairs)
    return pairs


def predictions(table):
    truth = table["truth"]
    pairs = automatic(table)
    index = {name: x[:, 1] for name, x in pairs.items()}
    thumb = {name: x[:, 0] for name, x in pairs.items()}
    # The earlier thumb is the sole added label for the assisted predictors.
    shifts = {
        name + "_assisted": truth[:, 0] + x[:, 1] - x[:, 0] for name, x in pairs.items()
    }
    terminal = table["terminal"]
    shifts["translated"] = truth[:, 0] + terminal[:, 1] - terminal[:, 0]
    sel = {}
    for key, scores, i in (
        ("auto", index, 1),
        ("thumb", thumb, 0),
        ("assisted", shifts, 1),
    ):
        pred, methods = choose(scores, truth[:, i], table["fold"])
        scores["selected_" + key] = pred
        sel[key] = methods
    return {**index, **shifts}, thumb, sel


def triage(table, index, thumb):
    import compare

    keys = ["roma_backward", "alltracker_box_similarity", "cotracker"]
    forecasts = np.stack([thumb[k] for k in keys], axis=1)
    dispersion = forecasts.var(axis=1).sum(axis=1)
    n = len(dispersion)
    budget = (n + 3) // 4
    mask = np.zeros(n, dtype=bool)
    mask[np.argsort(-dispersion, kind="stable")[:budget]] = True
    truth = table["truth"]
    target = truth[:, 1]
    auto = np.linalg.norm(index["selected_auto"] - target, axis=1)
    translated = np.linalg.norm(index["translated"] - target, axis=1)
    selected = np.where(mask, translated, auto)
    # Equal weight over all cyclic shifts gives exact marginal inclusion budget/n.
    uniform = (np.arange(n)[:, None] - np.arange(n)) % n < budget
    errors = {
        "auto": auto,
        "translated": translated,
        "targeted": selected,
        "random": np.where(uniform, translated, auto),
    }
    angles = np.arange(64) * np.pi / 32
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    for radius in [0.005, 0.01]:
        offsets = index["translated"] - target + radius * unit[:, None, :]
        errors[f"perturbed_{radius}"] = np.linalg.norm(offsets, axis=-1)
    diff = [
        ("targeted", "auto"),
        ("targeted", "random"),
        ("perturbed_0.005", "auto"),
        ("perturbed_0.01", "auto"),
    ]
    subset = {
        k: v[..., mask] for k, v in errors.items() if k not in {"random", "targeted"}
    }
    subset["thumb_auto"] = np.linalg.norm(
        thumb["selected_thumb"][mask] - truth[mask, 0], axis=1
    )
    pairs = automatic(table)
    hits = {}
    for i, name in enumerate(("thumb", "index")):
        estimates = {k: v[mask, i] for k, v in pairs.items()}
        reference = truth[mask, i]
        chosen, _ = choose(estimates, reference, table["fold"][mask])
        subset["subset_selected_" + name] = np.linalg.norm(chosen - reference, axis=1)
        hits[name] = {
            k: int((np.linalg.norm(v - reference, axis=1) <= 0.01).sum())
            for k, v in estimates.items()
        }
    visible = table["visible"][mask, 0] & table["terminal_visible"][mask, 0]
    subset_pairs = [("translated", "auto"), ("translated", "subset_selected_index")]
    offset = table["terminal"][:, 1] - table["terminal"][:, 0]
    substitute, _ = choose(
        {k: v[:, 0] + offset for k, v in pairs.items()}, target, table["fold"]
    )
    errors["estimated_thumb_offset"] = np.linalg.norm(substitute - target, axis=1)
    diff.append(("translated", "estimated_thumb_offset"))
    return {
        "budget": budget,
        "subset_ids": table["ids"][mask].tolist(),
        "all": compare.report(table["video"], errors, diff),
        "disagreement_subset": compare.report(
            table["video"][mask], subset, subset_pairs
        ),
        "subset_hits": hits,
        "disagreement_thumb_visible": compare.report(
            table["video"][mask][visible],
            {k: v[..., visible] for k, v in subset.items()},
            subset_pairs,
        ),
    }


def analyze(table):
    import compare

    index, thumb, selected = predictions(table)
    truth = table["truth"]
    i_errors = {k: np.linalg.norm(x - truth[:, 1], axis=1) for k, x in index.items()}
    t_errors = {k: np.linalg.norm(x - truth[:, 0], axis=1) for k, x in thumb.items()}
    assert (i_errors["cotracker"] <= 0.01).sum() == 56
    assert (i_errors["translated"] <= 0.01).sum() == 89
    primary = "roma_box_similarity"
    contrasts = [
        (primary, "cotracker"),
        (primary + "_assisted", primary),
        ("translated", "selected_auto"),
        ("selected_assisted", "selected_auto"),
        ("selected_auto", "cotracker"),
    ]
    same = i_errors["translated"] < 1e-8
    subsets = {
        "all": np.ones(len(truth), bool),
        "both_early_visible": table["visible"].all(axis=1),
        "both_early_and_terminal_visible": table["visible"].all(axis=1)
        & table["terminal_visible"].all(axis=1),
        "nontranslated": ~same,
    }
    selected_ids = [
        "cotracker",
        primary,
        primary + "_assisted",
        "translated",
        "selected_auto",
        "selected_assisted",
    ]
    index_reports = {}
    for name, mask in subsets.items():
        if not mask.any():
            continue
        errors = {
            k: v[mask]
            for k, v in i_errors.items()
            if name == "all" or k in selected_ids
        }
        index_reports[name] = compare.report(table["video"][mask], errors, contrasts)
    result = {
        "events": len(truth),
        "videos": len(set(table["video"])),
        "exact_translation": int(same.sum()),
        "fold_choices": selected,
        "index": index_reports,
        "thumb": compare.report(table["video"], t_errors, [(primary, "cotracker")]),
    }
    if "alltracker_backward" in table:
        result["triage"] = triage(table, index, thumb)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Companion directory with compare.py and gallery manifests",
    )
    parser.add_argument("points", type=Path)
    parser.add_argument("--alltracker", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    table = read(args.source, args.points, args.alltracker)
    result = analyze(table)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
