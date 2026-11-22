"""Select a generation using one rating, with the donor excluded on both candidates."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import METHODS, dataset, design, features, interval, predict
from fetch import choose, records


def candidates(feats):
    pairs = defaultdict(lambda: defaultdict(dict))
    paths = choose(-1)
    for row in records("annotations.jsonl"):
        if row["video_path"] in paths:
            assert row["split"] != "train"
            key = paths[row["video_path"]]["id"]
            pairs[row["uid"]][key, row["model"]][row["rater"]] = (
                row["score"] if row["related"] else -1
            )
    rows = []
    for prompt, clips in pairs.items():
        assert len(clips) == 2
        for selected, donors in clips.items():
            for donor, vote in donors.items():
                if not all(set(panel) - {donor} for panel in clips.values()):
                    continue
                for item, panel in clips.items():
                    target = np.mean(
                        [max(v, 0) for r, v in panel.items() if r != donor]
                    )
                    rows.append(
                        {
                            "uid": prompt,
                            "choice": str(selected) + donor,
                            "id": item[0],
                            "model": item[1],
                            "observed": item == selected,
                            "vote": vote if item == selected else 0,
                            "target": target,
                        }
                    )
    data = design(pd.DataFrame(rows).merge(feats, on="id", validate="many_to_one"))
    assert data.uid.nunique() == 33 and data.groupby("choice").size().eq(2).all()
    return data, set(pairs)


def choose_best(group, method):
    return group.loc[group[method] == group[method].max(), "target"].mean()


def evaluate(feats, peer):
    test, excluded = candidates(feats)
    train = dataset(feats, peer=peer)
    train = train[~train.uid.isin(excluded)]
    methods = ["av", "av+one", "av+good", "av+four", "sync", "sync+one", "sync+good"]
    for method in methods:
        test[method] = predict(train, test, METHODS[method])
        if "+" in method:
            test.loc[~test.observed, method] = test.loc[
                ~test.observed, method.split("+")[0]
            ]
    results = []
    for _, s in test.groupby("choice"):
        m = {name: choose_best(s, name) for name in ["full", *methods]}
        results.append(
            {
                "uid": s.uid.iloc[0],
                "random": s.target.mean(),
                "best": s.target.max(),
                **m,
            }
        )
    decisions = pd.DataFrame(results).groupby("uid").mean()
    return {
        "n_prompts": len(decisions),
        "n_rotations": len(results),
        "calibration_clips": train.id.nunique(),
        "mean_score_selected": decisions.mean().to_dict(),
        "gain_ordinal": interval(decisions["av+one"] - decisions["av"]),
        "gain_over_raw": interval(decisions["av+one"] - decisions["full"]),
        "gain_single_score": interval(decisions["sync+one"] - decisions["full"]),
    }


if __name__ == "__main__":
    feats = features("scores.jsonl")
    result = {
        "bench_calibration": evaluate(feats, False),
        "distinct_rater_calibration": evaluate(feats, True),
    }
    Path("selection.json").write_text(json.dumps(result, indent=2) + "\n")
