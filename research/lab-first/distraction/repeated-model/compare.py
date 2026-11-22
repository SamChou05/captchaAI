"""Compare extra automated forecasts with independent photo cleanup judgments."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_forecast(path, ids):
    with path.open() as f:
        rows = list(csv.reader(f))
    assert len(rows) == len(ids) and {r[0] for r in rows} == set(ids)
    rates = {}
    for key, a, b in rows:
        x, y = int(a), int(b)
        assert min(x, y) >= 0 and x + y <= 100
        rates[key] = [x / 100, y / 100]
    return rates


def alternatives(pred, extra):
    proposer = pred["codex"]
    result = {
        "start": pred["blend_base"],
        "proposer": proposer,
        "trained": pred["base"],
    }
    for cost in (1, 3):
        # Each available additional reader in turn, or all three.
        direct = (
            (proposer + extra) / 2 if cost == 1 else (proposer + extra.sum(axis=0)) / 4
        )
        result[f"direct{cost}"] = direct
        result[f"models{cost}"] = (pred["base"] + direct) / 2
        for kind in ("point", "bit"):
            key = f"{kind}{cost}"
            if key not in pred:
                continue
            result[key] = pred["blend_" + key]
            result["unblended_" + key] = pred[key]
            # Cross each single-reader forecast with all human-review draws.
            crossed = (pred[key][:, None] + direct[None]) / 2
            result["both_" + key] = crossed.reshape(-1, *crossed.shape[-2:])
    return result


def summarize(scores):
    means = {key: v[0].tolist() for key, v in scores.items()}
    changes = {}
    for cost in (1, 3):
        comparisons = [(f"models{cost}", "start")]
        for kind in ("point", "bit"):
            key = f"{kind}{cost}"
            if key not in scores:
                continue
            comparisons.extend(
                [
                    (key, "start"),
                    (key, f"models{cost}"),
                    (key, f"direct{cost}"),
                    ("both_" + key, f"models{cost}"),
                    ("unblended_" + key, f"models{cost}"),
                    ("unblended_" + key, f"direct{cost}"),
                ]
            )
        for name, baseline in comparisons:
            delta = scores[name] - scores[baseline]
            changes[name + " minus " + baseline] = np.vstack(
                [delta[0], np.quantile(delta[1:], [0.025, 0.975], axis=0)]
            ).T.tolist()
    return {"scores": means, "difference_and_ci": changes}


def specialist_predictions(items, specialist, fold):
    proposer = np.array([r["direct"] for r in items])[None]
    pred = {"codex": proposer}
    for key, src in [
        ("base", "specialist"),
        ("point1", "spec_point1"),
        ("point3", "spec_point3"),
    ]:
        pred[key] = specialist[src][fold]
        pred["blend_" + key] = (pred[key] + proposer) / 2
    return pred


def study(run, old, items, standing, panels, readers, draws, specialist):
    users, photos = run.bootstrap(items, draws)
    extra = np.array([[reader[r["id"]] for r in items] for reader in readers])
    scores = {}
    if specialist is not None:
        assert list(specialist["ids"]) == [r["id"] for r in items]
        assert list(specialist["panels"]) == panels
    for fold, panel in enumerate(panels):
        y = run.targets(items, panel, users)
        pred = (
            run.predict(old, items, standing, panel)
            if specialist is None
            else specialist_predictions(items, specialist, fold)
        )
        for key, value in alternatives(pred, extra).items():
            s = run.score(value, y, photos)
            scores[key] = scores.get(key, 0) + s
    return summarize({k: v / len(panels) for k, v in scores.items()})


def main(root, forecasts, draws, specialist_dir):
    # Import the original frozen confirmation code without duplicating models or metrics.
    sys.path[:0] = [str(root / "confirm"), str(root)]
    import run

    old, items = run.tables(root, False), run.tables(root / "confirm", True)
    ids = [r["id"] for r in items]
    readers = [load_forecast(path, ids) for path in forecasts]
    high = [r for r in items if len(r["panel"][0]["workers"])]
    low = [r for r in items if len(r["panel"][4]["workers"])]
    assert len(high) == len(low) == 80
    results = {
        "metrics": ["top_half_hit", "offer_versus_keep"],
        "bootstrap_draws": draws,
    }
    for key, subset, standing, panels in [
        ("screened", high, False, [1, 2, 3]),
        ("standing", high, True, [1, 2, 3]),
        ("initial_only", low, False, [4, 5]),
    ]:
        specialist = None
        if specialist_dir is not None:
            with np.load(specialist_dir / (key + "_forecasts.npz")) as data:
                specialist = dict(data)
        results[key] = study(
            run, old, subset, standing, panels, readers, draws, specialist
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=HERE.parent)
    parser.add_argument(
        "--readers",
        type=Path,
        nargs=3,
        default=[HERE / f"reader{k}.csv" for k in (1, 2, 3)],
    )
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument(
        "--specialist", type=Path, help="Use specialist forecasts from this directory"
    )
    args = parser.parse_args()
    main(args.base.resolve(), args.readers, args.draws, args.specialist)
