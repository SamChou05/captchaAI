"""Test how an existing vote helps predict another person's judgment of the same clip."""

import numpy as np
from common import (
    AXES,
    MODEL_NAMES,
    aggregate,
    bands_for,
    data_arrays,
    interval,
    ordered,
    predict,
    splits,
    two_scores,
)

MEASURES = ["ordinal_mse", "ordinal_mae", "binary_brier", "binary_accuracy"]


def losses(pred, y):
    p = np.clip(pred, [1, 0], [5, 1])
    delta = p - y
    return np.column_stack(
        [
            delta[:, 0] ** 2,
            np.abs(delta[:, 0]),
            delta[:, 1] ** 2,
            0.5 + np.sign(p[:, 1] - 0.5) * (y[:, 1] - 0.5),
        ]
    )


def analysis(rows):
    n = len(rows)
    group = np.array([r["group"] for r in rows])
    x = data_arrays(rows)
    results = {}
    for i, m in enumerate(AXES[:2]):
        gathered = {}
        disagreement = np.array(
            [(r["phyjudge_pos"][i] >= 0.5) != (r["qwen_pos"][i] >= 0.5) for r in rows]
        )
        for test, vs in splits(rows):
            ix, source, target, weight = ordered(vs)
            te = test[ix]
            tr = ~te
            y = two_scores(target[:, i])
            obs = two_scores(source[:, i])
            mean = np.average(y[tr], weights=weight[tr], axis=0)
            raw = {"constant": np.tile(mean, (te.sum(), 1)), "human": obs[te]}
            for name in MODEL_NAMES:
                scores = np.array([[r[name][i], r[name + "_pos"][i]] for r in rows])
                raw[name] = scores[ix[te]]
            prior = np.array([r["phyjudge"][i] for r in rows])[:, None]
            for reader in ["answers", "replicate"]:
                raw[reader] = two_scores(np.array([r[reader][i] for r in rows]))[ix[te]]
            views = {
                "all": data_arrays(rows, with_codex=True)[ix],
                "ensemble": x[ix],
                "single": prior[ix],
                "probe": x[ix, -1:],
            }
            design = {"calibrated_human": obs[:, :1]}
            for name, view in views.items():
                design[name] = view
                design[name + "_vote"] = np.column_stack([view, obs[:, 0]])
                design[name + "_bit"] = np.column_stack([view, obs[:, 1]])
            design["ensemble_automatic"] = np.column_stack(
                [x[ix], np.array([r["phyjudge_pos"][i] for r in rows])[ix]]
            )
            for name, v in design.items():
                raw[name] = predict(v, y, weight, tr, te)
            for name, pred in raw.items():
                loss = losses(pred, y[te])
                if name not in gathered:
                    gathered[name] = np.zeros((n, len(MEASURES)))
                gathered[name] += aggregate(ix[te], weight[te], loss, n)
        results[m] = {}
        for pop, mask in [
            ("all", np.ones(n, dtype=bool)),
            ("models_disagree", disagreement),
        ]:
            if not np.any(mask):
                continue
            band = bands_for(group[mask])
            baseline = {
                k: dict(zip(MEASURES, v[mask].mean(axis=0).round(5)))
                for k, v in gathered.items()
            }
            result = {"n": int(mask.sum()), "mean": baseline}
            pairs = [
                (name + "_" + kind, name) for name in views for kind in ("vote", "bit")
            ]
            pairs.extend(
                [
                    ("ensemble_vote", "ensemble_automatic"),
                    ("ensemble_bit", "ensemble_vote"),
                    ("human", "phyjudge"),
                    ("human", "ensemble"),
                    ("human", "codex"),
                    ("human", "all"),
                    ("all_vote", "phyjudge"),
                    ("ensemble_vote", "single"),
                ]
            )
            for a, b in pairs:
                delta = gathered[a][mask] - gathered[b][mask]
                result[a + "_minus_" + b] = {
                    s: interval(band, val) for s, val in zip(MEASURES, delta.T)
                }
            results[m][pop] = result
    return results
