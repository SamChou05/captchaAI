"""Evaluate released model outputs as extra features on matched text-cue trials."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analyze import data, report, timing_model

d, x = data()
d["image"] = d.img_name.map(lambda s: Path(s).stem)
features = pd.read_csv("seek.csv")
scores = d[["image", "tgt_id"]].merge(features, on=["image", "tgt_id"], how="left")
scores["vlm_err"] = np.hypot(scores.vlm_x - x.cx, scores.vlm_y - x.cy)
cols = [
    "pred_count",
    "pred_last",
    "pred_nearest",
    "pred_travel",
    "sft_count",
    "sft_last",
    "sft_nearest",
    "sft_travel",
    "vlm_time",
    "vlm_err",
]
selected = scores.pred_count.notna() & (d.cue == "t") & d.peer.notna()
out = d.copy()
labels = d[["log", "fast"]].to_numpy()
for domain in d.category.unique():
    for half in [0, 1]:
        train = (d.category != domain) & (d.person_fold != half)
        base = train & ~d.image.isin(features.image)
        calibration = train & selected
        test = (d.category == domain) & (d.person_fold == half) & selected
        model = timing_model(x[base], labels[base], d.loc[base, "w"])
        predictions = model.predict(x, thread_count=3)
        out.loc[test, "base"] = predictions[test, 0]
        out.loc[test, "base_p"] = np.clip(predictions[test, 1], 0, 1)
        residual = labels - predictions
        f = scores[cols].copy()
        f["peer"] = d.peer - predictions[:, 0]
        for name, fields in [
            ("auto", cols),
            ("human", [*cols, "peer"]),
            ("only_peer", ["peer"]),
        ]:
            z = StandardScaler().fit(f.loc[calibration, fields]).transform(f[fields])
            correction = Ridge(alpha=40, fit_intercept=False).fit(
                z[calibration],
                residual[calibration],
                sample_weight=d.loc[calibration, "w"],
            )
            result = predictions[test] + correction.predict(z[test])
            out.loc[test, name] = result[:, 0]
            out.loc[test, name + "_p"] = np.clip(result[:, 1], 0, 1)
out[selected].to_csv("seek_result.csv", index=False)
report(out[selected], "seek_result", ["base", "auto", "human", "only_peer", "peer"])
