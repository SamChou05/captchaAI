"""Evaluate frozen specialist predictions against the released packet key."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    assert len(set(r["id"] for r in rows)) == len(rows)
    return rows


def interval(values, category):
    _, groups = np.unique(category, return_inverse=True)
    sums = np.bincount(groups, weights=values)
    counts = np.bincount(groups)
    rng = np.random.default_rng(429)
    sampled = rng.integers(len(sums), size=(5000, len(sums)))
    boot = np.sum(sums[sampled], 1) / np.sum(counts[sampled], 1)
    return (100 * np.percentile(boot, [2.5, 97.5])).tolist()


def metric(ok):
    return dict(n=len(ok), correct=int(np.sum(ok)), pct=100 * np.mean(ok) if len(ok) else None)


def choices(rows):
    scores = np.array([r["front_scores"] for r in rows])
    ordered = np.sort(scores, axis=1)
    return scores.argmax(1), ordered[:, -1] - ordered[:, -2]


def packet(root, folder, prior=None):
    lock = read(folder / "lock.json")
    assert lock["predictions"] == digest(folder / "predictions.jsonl")
    assert lock["manifest"] == digest(root / "manifest.json")
    rows = jsonl(folder / "predictions.jsonl")
    manifest = read(root / "manifest.json")
    ids = [r["id"] for r in rows]
    assert [r["id"] for r in manifest] == ids
    category = np.array([r["category"] for r in manifest])
    key = read(root / "key.json")
    truth = np.array([key[i] for i in ids])
    assert set(key) == set(ids)
    choice, gap = choices(rows)
    assert np.array_equal(choice, [r["choice"] for r in rows])
    constrained = np.array([r["constrained_choice"] for r in rows])
    mono = np.array(
        [min(range(4), key=lambda j: abs((r["azimuth_deg"][j] + 180) % 360 - 180)) for r in rows]
    )
    ok = choice == truth
    exposure = read(folder / "overlap.json")
    overlap = np.isin(ids, exposure["v1-train"]["packet_included"])
    direction = np.isin(ids, exposure["v1-train"]["packet_directional"])
    order = np.argsort(gap, kind="stable")
    review = {}
    for n in sorted({10, 20, (len(rows) + 3) // 4, len(rows) // 2}):
        review[str(n)] = dict(
            mistakes_in_lowest_margins=int((~ok[order[:n]]).sum()),
            random_review_expected=n * (~ok).mean(),
            remaining=metric(ok[order[n:]]),
        )
    results = dict(
        primary=metric(ok),
        category_bootstrap_95=interval(ok, category),
        category_macro_pct=100 * np.mean([ok[category == c].mean() for c in np.unique(category)]),
        constrained=metric(constrained == truth),
        decisions_changed=int((choice != constrained).sum()),
        nearest_argmax_yaw=metric(mono == truth),
        review_by_margin=review,
        v1_exposed=metric(ok[overlap]),
        v1_direction_labeled=metric(ok[direction]),
        v1_absent=metric(ok[~overlap]),
        errors=[i for i, v in zip(ids, ok) if not v],
        by_category={c: metric(ok[category == c]) for c in np.unique(category)},
    )
    if prior:
        _, previous = choices(jsonl(prior))
        transfer = {}
        for fraction in (0.25, 0.5):
            cutoff = float(np.quantile(previous, fraction))
            transfer[str(fraction)] = dict(
                cutoff=cutoff, automatic=metric(ok[gap >= cutoff]), review=metric(ok[gap < cutoff])
            )
        results["primary_margin_thresholds"] = transfer
    if (folder / "qwen.jsonl").exists():
        qrows = jsonl(folder / "qwen.jsonl")
        assert [r["id"] for r in qrows] == ids
        q = np.array([r["choice"] for r in qrows])
        qa = q == truth
        results["qwen"] = dict(
            overall=metric(qa),
            no_v1_id=metric(qa[~overlap]),
            agree=metric(ok[choice == q]),
            different_v2=metric(ok[choice != q]),
            different_qwen=metric(qa[choice != q]),
            both_wrong=int((~ok & ~qa).sum()),
            accuracy_minus_v2_pp=100 * (qa.mean() - ok.mean()),
            delta_95=interval(qa.astype(float) - ok, category),
        )
    return results


def control():
    from control import CATEGORIES

    root = Path(".work/coco")
    train = read(root / "manifest.json")
    lookup = {x["uid"]: x for x in read(root / "labels.json")}
    pairs = []
    for r, p in zip(train, jsonl("control.jsonl"), strict=True):
        assert p["id"] == r["id"]
        for j, path in enumerate(r["views"]):
            ident = Path(path).stem
            key = lookup[ident]
            truth = int(key["direction"])
            predicted = int(((p["azimuth_deg"][j] + 22.5) % 360) // 45)
            pairs.append((CATEGORIES[int(key["class"])], truth, predicted, p["front_scores"][j]))
    hits = []
    comparisons = 0
    for c, label, _, s in pairs:
        if label != 0:
            continue
        negatives = [t[3] for t in pairs if t[0] == c and t[1] != 0]
        probs = []
        for sample in itertools.combinations(negatives, 3):
            peak = max(sample)
            probs.append(1.0 if s > peak else 1 / (1 + sample.count(s)) if s == peak else 0.0)
        comparisons += len(probs)
        hits.append(np.mean(probs))
    actual = np.array([r[1] for r in pairs])
    pred = np.array([r[2] for r in pairs])
    distance = np.abs((actual - pred + 4) % 8 - 4)
    return dict(
        strict_8class=metric(actual == pred),
        within_one_bin=metric(distance <= 1),
        front_sensitivity=metric(pred[actual == 0] == 0),
        front_specificity=metric(pred[actual != 0] != 0),
        four_photos=dict(
            front_images=len(hits),
            possible_distractor_sets=comparisons,
            equal_positive_weight_pct=100 * np.mean(hits),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--folder", type=Path, default=Path("."))
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    result = packet(args.root, args.folder, args.prior) if args.root else control()
    print(json.dumps(result, indent=2, allow_nan=False))
