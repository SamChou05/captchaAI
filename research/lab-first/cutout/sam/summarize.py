"""Reproduce the Table 12 check and summarize frozen first-mask predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path):
    with np.load(path) as archive:
        z = dict(archive)
    count = len(z["row"])
    assert z["iou"].shape == z["scores"].shape == (count, 3)
    n_features = len(z["feature_names"])
    assert z["features"].shape == (count, 3, n_features)
    assert z["single_features"].shape == (count, n_features)
    assert np.array_equal(z["scores"], z["features"][:, :, 0])
    assert np.array_equal(z["single_scores"], z["single_features"][:, 0])
    for a in z.values():
        if a.dtype.kind == "f":
            assert np.isfinite(a).all()
    single = z["single_iou"].astype(float)
    predicted = z["iou"][np.arange(count), z["scores"].argmax(1)].astype(float)
    best = z["iou"].max(1).astype(float)
    sources = {k: z["source"] == k for k in np.unique(z["source"])}
    if "pc" in sources:
        sources["real"] = sources["pc"] | sources["mobile"]
        assert len(np.unique(z["row"][sources["real"]])) == sources["real"].sum()
    results = {}
    for dataset in np.unique(z["dataset"]):
        for source, match in sources.items():
            keep = (z["dataset"] == dataset) & match
            groups = []
            for stem in np.unique(z["full_stem"][keep]):
                subset = keep & (z["full_stem"] == stem)
                groups.append(
                    [
                        single[subset].mean(),
                        single[subset].std(),
                        predicted[subset].mean(),
                        best[subset].mean(),
                    ]
                )
            avg, sd, max_score, oracle = 100 * np.mean(groups, axis=0)
            results[f"{dataset}/{source}"] = {
                "objects": len(groups),
                "points": int(keep.sum()),
                "iou_pct_single": avg,
                "mean_within_object_sd": sd,
                "iou_pct_predicted_best_of_three": max_score,
                "iou_pct_oracle_best_of_three": oracle,
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    report = {}
    for path in args.files:
        report.update(summarize(path))
    print(json.dumps(report, indent=2))
