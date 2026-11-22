"""Does one real class verification help decide which proposed COCO additions to keep?"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def merge_scores():
    streams = [read(path) for path in ("qwen.jsonl", "detector.jsonl", "menu.jsonl")]
    rows = []
    for q, d, m in zip(*streams, strict=True):
        assert q["id"] == d["id"] == m["id"]
        rows.append(json.dumps(q | d | m, separators=(",", ":")))
    Path("scores.jsonl").write_text("\n".join(rows) + "\n")


def data():
    rows = read("sample.jsonl")
    assert len(rows) == len({r["image"] for r in rows}) == 533
    ids = [r["id"] for r in rows]
    scores = read("scores.jsonl")
    assert ids == [r["id"] for r in scores]
    rf = np.array([s["rf"] for s in scores])
    q = np.array([s["yes"] - s["no"] for s in scores])[:, None]
    menu = np.array([r["menu_log_odds"] for r in scores])[:, None]
    boxes = np.array([r["bbox"] for r in rows])
    sizes = boxes[:, 2:] - boxes[:, :2]
    context = np.column_stack(
        (np.log1p(sizes), [[np.log1p(r["existing"]), r["old_iou"], r["cover"]] for r in rows])
    )
    y = np.array([np.mean(r["panel"]) > 0.5 for r in rows], dtype=int)
    h = np.array([np.mean(r["flag"]) for r in rows])
    labels = np.array([[r["class"]] for r in rows])
    features = {
        "context": context,
        "detector": np.c_[context, rf],
        "qwen": np.c_[context, q],
        "original": np.c_[context, rf, q],
        "menu": np.c_[context, menu],
        "full": np.c_[context, rf, q, menu],
    }
    return rows, features, rf[:, 0], q[:, 0], labels, y, h


def predict(x, classes, y, h, splits, with_vote=False, tree=False):
    # Return both possible posterior scores, one per value of the single vote.
    # Integrate exactly over donors; each training or test image has total weight one.
    out = np.empty((len(x), 2))
    for train, test in splits:
        numeric = StandardScaler().fit(x[train]).transform(x)
        cat = (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            .fit(classes[train])
            .transform(classes)
        )
        feat = np.column_stack([numeric, cat])
        estimator = (
            HistGradientBoostingClassifier(
                max_iter=80,
                learning_rate=0.06,
                max_leaf_nodes=5,
                l2_regularization=3,
                random_state=27,
            )
            if tree
            else LogisticRegression(C=1, max_iter=500)
        )
        if with_vote:
            options = [np.c_[feat, np.full(len(x), bit)] for bit in [0, 1]]
            weights = np.r_[1 - h[train], h[train]]
            estimator.fit(
                np.vstack([f[train] for f in options]), np.tile(y[train], 2), sample_weight=weights
            )
            out[test] = np.column_stack([estimator.predict_proba(f[test])[:, 1] for f in options])
        else:
            estimator.fit(feat[train], y[train])
            out[test] = estimator.predict_proba(feat[test])[:, 1, None]
    return out


def outcomes(probs, h, y):
    weights = np.c_[1 - h, h]
    keep = (weights * (probs > 0.5)).sum(axis=1)
    return {
        "accuracy": y * keep + (1 - y) * (1 - keep),
        "brier": (weights * (probs - y[:, None]) ** 2).sum(axis=1),
        "supported_kept": y * keep,
        "unsupported_kept": (1 - y) * keep,
    }


def average(values, subset):
    return {key: float(arr[subset].mean()) for key, arr in values.items()}


def delta(a, b, subset):
    # Paired image bootstrap, conditional on fitted models and recorded panels.
    diff = (a - b)[subset]
    samples = np.random.default_rng(81).choice(diff, size=(5000, len(diff)), replace=True)
    return [float(diff.mean()), *np.quantile(samples.mean(axis=1), [0.025, 0.975])]


def compare(auto, plus, mask):
    return {
        "images": int(mask.sum()),
        "automatic": average(auto, mask),
        "plus_one": average(plus, mask),
        "accuracy_gain": delta(plus["accuracy"], auto["accuracy"], mask),
        "brier_reduction": delta(auto["brier"], plus["brier"], mask),
    }


def timing(times):
    values = np.concatenate(times)
    weights = np.concatenate([np.full(len(t), 1 / len(t)) for t in times])
    order = np.argsort(values)
    median = values[order][np.searchsorted(weights[order].cumsum(), weights.sum() / 2)]
    return {
        "votes": len(values),
        "item_weighted_median": float(median),
        "item_weighted_within_2.4s": float(np.average(values <= 2.4, weights=weights)),
        "pooled_quartiles": np.quantile(values, [0.25, 0.5, 0.75]).tolist(),
        "pooled_within_2.4s": float((values <= 2.4).mean()),
    }


def split_panel(rows, salt=""):
    votes = []
    times = []
    refs = []
    eligible = []
    for row in rows:
        chosen = np.array(
            [hashlib.sha256((salt + key).encode()).digest()[0] < 85 for key in row["panel_ids"]]
        )
        panel = np.array(row["panel"])
        eligible.append(chosen.any() and (~chosen).sum() >= 5)
        votes.append(panel[chosen])
        times.append(np.array(row["unsuggested_seconds"])[chosen])
        refs.append(panel[~chosen].mean() if (~chosen).any() else 0.0)
    return np.array(refs), votes, times, np.array(eligible)


def panel_sensitivity(rows, x, classes, folds, salt=""):
    refs, votes, _, eligible = split_panel(rows, salt)
    target = (refs > 0.5).astype(int)
    h = np.array([v.mean() if len(v) else 0.0 for v in votes])
    train_sets = [(train[eligible[train]], test) for train, test in folds]
    a, b = [
        outcomes(predict(x, classes, target, h, train_sets, with_vote=use), h, target)
        for use in (False, True)
    ]
    return a, b, eligible


def timed_policy(automatic, assisted, votes, times, y):
    # If the recorded classification exceeded 2.4 s, use the automatic answer.
    on_time = [np.asarray(t) <= 2.4 for t in times]
    fraction = np.array([t.mean() for t in on_time])
    h = np.array([np.asarray(v)[t].mean() if t.any() else 0.0 for v, t in zip(votes, on_time)])
    base = outcomes(automatic, h, y)
    aided = outcomes(assisted, h, y)
    return {k: (1 - fraction) * base[k] + fraction * aided[k] for k in base}


def secondary(rows, features, classes, folds, partitions):
    x = features["full"]
    refs, clean, times, eligible = split_panel(rows)
    assert eligible.all()
    target = (refs > 0.5).astype(int)
    assisted = {}
    result = {"panel_ties": int((refs == 0.5).sum())}
    automatic = predict(x, classes, target, None, folds)
    base = outcomes(automatic, np.zeros(len(rows)), target)
    for name, votes, durations in [
        ("prompted", [r["flag"] for r in rows], [r["seconds"] for r in rows]),
        ("unprompted", clean, times),
    ]:
        h = np.array([np.mean(v) for v in votes])
        plus = predict(x, classes, target, h, folds, with_vote=True)
        assisted[name] = outcomes(plus, h, target)
        result[name + "_seconds"] = timing(durations)
        limited = timed_policy(automatic, plus, votes, durations, target)
        for subset, mask in partitions.items():
            result.setdefault(subset, {})[name] = compare(base, assisted[name], mask)
            result[subset][name + "_2.4s"] = compare(base, limited, mask)
    for subset, mask in partitions.items():
        result[subset]["unprompted_vs_prompted"] = delta(
            assisted["unprompted"]["accuracy"], assisted["prompted"]["accuracy"], mask
        )
    result["excluding_ties"] = compare(base, assisted["unprompted"], refs != 0.5)
    h = np.array([np.mean(v) for v in clean])
    every = partitions["pooled"]
    result["unprompted_alone"] = average(
        outcomes(np.tile([0.0, 1.0], (len(x), 1)), h, target), every
    )
    for name, features_for_model, tree in [
        ("original", features["original"], False),
        ("boosting", x, True),
    ]:
        models = [
            outcomes(
                predict(features_for_model, classes, target, h, folds, with_vote=use, tree=tree),
                h,
                target,
            )
            for use in [False, True]
        ]
        result[name] = compare(*models, every)
    # Exclude panelists who also answered the suggested version for that box.
    fresh = []
    for row in rows:
        take = ~np.array(row["also_prompted"])
        fresh.append(
            {
                key: np.asarray(row[key])[take]
                for key in ("panel", "panel_ids", "unsuggested_seconds")
            }
        )
    result["no_prompted_exposure"] = compare(*panel_sensitivity(fresh, x, classes, folds))
    result["no_prompted_exposure"]["votes_also_prompted"] = sum(
        sum(r["also_prompted"]) for r in rows
    )
    # Independent global allocations of the panelists to donor/reference roles.
    result["alternative_panel_splits"] = []
    for seed in range(10):
        a, b, eligible = panel_sensitivity(rows, x, classes, folds, salt=f"{seed}:")
        result["alternative_panel_splits"].append(
            {
                "eligible_images": int(eligible.sum()),
                "accuracy_gain": float((b["accuracy"] - a["accuracy"])[eligible].mean()),
                "brier_reduction": float((a["brier"] - b["brier"])[eligible].mean()),
            }
        )
    return result


def main():
    rows, feats, detect, qwen, classes, y, h = data()
    initial = np.arange(len(y)) < 400
    followup = ~initial
    all_items = np.ones(len(y), bool)
    # The last 133 images are only predicted by models trained on the first 400.
    final_split = (np.flatnonzero(initial), np.flatnonzero(followup))
    splits = list(KFold(5, shuffle=True, random_state=27).split(y[initial])) + [final_split]
    results = {
        "panel_counts": {
            "total": sum(len(r["panel"]) for r in rows),
            "nonmatching": sum(len(r["panel"]) - sum(r["panel"]) for r in rows),
            "abstentions": sum(r["panel_abstentions"] for r in rows),
            "majority_actually_abstained": sum(
                r["panel_abstentions"] > len(r["panel"]) / 2 for r in rows
            ),
        }
    }
    for name, mask in [("initial", initial), ("followup", followup)]:
        subset = [r for r, keep in zip(rows, mask) if keep]
        results[name + "_sample"] = {
            "images": len(subset),
            "classes": len(set(classes[mask].ravel())),
            "majority_support": int(y[mask].sum()),
            "panel_ties": int(sum(np.mean(r["panel"]) == 0.5 for r in subset)),
            "panel_votes": sum(len(r["panel"]) for r in subset),
            "donor_seconds": timing([r["seconds"] for r in subset]),
            "suggested_acceptance": float(h[mask].mean()),
            "unsuggested_acceptance": float(np.mean([np.mean(r["panel"]) for r in subset])),
        }
    choices = {
        "always_keep": np.ones((len(y), 2)),
        "one_user": np.tile([0, 1], (len(y), 1)),
        "qwen_raw": (qwen > 0)[:, None],
        "detector_raw": (detect >= 0.3)[:, None],
    }
    for key, x in feats.items():
        choices[key] = predict(x, classes, y, h, splits)
    for name, mask in [("initial", initial), ("followup", followup)]:
        results[name + "_baselines"] = {
            k: average(outcomes(p, h, y), mask) for k, p in choices.items()
        }
    predictions = {}
    for name in ["original", "full"]:
        a = outcomes(choices[name], h, y)
        b = outcomes(predict(feats[name], classes, y, h, splits, with_vote=True), h, y)
        predictions[name] = a, b
        results[name + "_initial"] = compare(a, b, initial)
        results[name + "_followup"] = compare(a, b, followup)
    x = feats["full"]
    a, b = predictions["full"]
    results["full_pooled"] = compare(a, b, all_items)
    groups = np.array([r["group"] for r in rows])
    for name, folds, tree in [
        ("held_out_supercategories", list(GroupKFold(5).split(y, groups=groups)), False),
        ("boosting", splits, True),
    ]:
        models = [
            outcomes(predict(x, classes, y, h, folds, with_vote=use, tree=tree), h, y)
            for use in [False, True]
        ]
        results[name] = compare(*models, all_items)
    for name, mask in [
        ("full_frame_detection", detect >= 0.3),
        ("below_detection_threshold", detect < 0.3),
    ]:
        results[name] = compare(a, b, mask)
        results[name]["majority_support"] = int(y[mask].sum())
    rem = np.array([r["rem_iou"] >= 0.5 for r in rows], int)
    results["rem_overlap"] = {
        "matched": int(rem.sum()),
        "of_matches_majority_support": int(y[rem == 1].sum()),
    }
    # Look at corroborated instances, without treating unmatched COCO-ReM boxes as false.
    results["rem_overlap"]["supported_kept_gain"] = delta(
        b["supported_kept"], a["supported_kept"], rem == 1
    )
    results["split_reference"] = secondary(
        rows,
        feats,
        classes,
        splits,
        {"initial": initial, "followup": followup, "pooled": all_items},
    )
    # Sham vote: permute donor rates in the same class and study partition.
    rng = np.random.default_rng(19)
    controls = []
    for _ in range(20):
        fake = h.copy()
        for cls in np.unique(classes):
            for partition in [initial, followup]:
                idx = np.flatnonzero((classes.ravel() == cls) & partition)
                fake[idx] = rng.permutation(h[idx])
        model = predict(x, classes, y, fake, splits, with_vote=True)
        controls.append(average(outcomes(model, fake, y), all_items))
    results["mean_of_20_class_shuffles"] = {k: float(np.mean([s[k] for s in controls])) for k in a}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        merge_scores()
    main()
