"""Evaluate selection on pairs of same-cartoon captions ranked oppositely by automated judges."""

import numpy as np
from analyze import votes
from transfer import panel


def run():
    cartoons, target, feat, inputs, cold = panel()
    n = len(cartoons)
    pairs = np.triu_indices(feat.shape[1], 1)
    first, second = pairs
    diff = feat[:, first] - feat[:, second]
    codex = diff[:, :, 1]
    expert = diff[:, :, 0]
    target_diff = target[:, first] - target[:, second]
    mask = codex * expert < 0
    assert np.all(mask.sum(1) > 0)

    def evaluate(margin):
        signs = np.where(margin == 0, codex, margin)
        values = target[:, second] + (signs > 0)[:, :, None] * target_diff
        return np.array([v[m].mean(axis=0) for v, m in zip(values, mask)])

    rng = np.random.default_rng(738)
    values = {"codex": [evaluate(codex)], "expert": [evaluate(expert)]}
    for _ in range(100):
        h = votes(inputs, rng)
        z = votes(cold, rng)[:, :, 0]
        for name, v in [
            ("first", z),
            ("one", h[:, :, 0]),
            ("three", h[:, :, 1]),
            ("eight", h[:, :, 2]),
            ("many", h[:, :, 3]),
        ]:
            values.setdefault(name, []).append(evaluate(v[:, first] - v[:, second]))
    avg = {k: np.mean(v, axis=0) for k, v in values.items()}
    sample = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    table = {
        name: {
            "mean": v.mean(0).tolist(),
            "ci_vs_codex": np.quantile(
                sample @ (v - avg["codex"]), [0.025, 0.975], axis=0
            ).tolist(),
        }
        for name, v in avg.items()
    }
    return {"pairs": int(mask.sum()), "total_pairs": len(first) * n, "table": table}
