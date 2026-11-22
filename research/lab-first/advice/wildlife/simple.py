"""Test whether learning only the size of the suggestion effect is more data efficient."""

import json
from pathlib import Path

import numpy as np
from policy import interval, values
from study import Study, pools, sample


def group_model(d, draws=100):
    truth = d.design(d.gold)
    prob = d.design(d.posterior)["agrees"]
    right = truth["agrees"].astype(bool)
    prior = np.array([-0.1, 0.1])
    out = {}
    sizes = {}
    rng = np.random.default_rng(90475)
    for rot in range(3):
        more = d.target(d.correct, d.partition != rot)
        effects = more[:, 1] - more[:, 0]
        for fold in range(5):
            take = d.fold == fold
            _, w = pools(d, fold)

            def all_rate(mask):
                return np.sum(w[mask] * effects[mask]) / w[mask].sum()

            extra = np.array([all_rate(~right), all_rate(right)])
            for j in range(draws):
                i, no, yes, _ = sample(d, rot, fold, 128, rng)
                lab = right[i].astype(int)
                count = np.bincount(lab, minlength=2)
                actual = yes - no
                auto = truth["delta"]["blend"][i]
                response = np.bincount(lab, actual, minlength=2)
                synth = np.bincount(lab, auto, minlength=2)
                # Magnitude-only model has the same show/withhold decision for any positive scale.
                mag = np.mean(actual * (2 * lab - 1))
                mean = max(0.001, (0.1 + mag) / 2)
                model = dict(
                    prior=prior,
                    fresh=(prior * 32 + response) / (32 + count),
                    raw=response / count,
                    synth=(prior * 32 + synth) / (32 + count),
                    all=extra,
                    magnitude=np.array([-mean, mean]),
                )
                for k, v in model.items():
                    if k not in out:
                        out[k] = np.zeros((3, draws, len(take)))
                    out[k][rot, j, take] = v[0] + prob[take] * (v[1] - v[0])
                    sizes.setdefault(k, []).append(v)
    return out, {k: np.mean(v, 0).tolist() for k, v in sizes.items()}


def run():
    d = Study()
    preds, mean = group_model(d)
    score = values(d, preds, set(preds), 2000, True)
    effects = {}
    for a, b in [
        ("fresh", "prior"),
        ("fresh", "synth"),
        ("raw", "prior"),
        ("all", "prior"),
        ("magnitude", "prior"),
    ]:
        effects[a + "−" + b] = {
            m: interval(score[a][m] - score[b][m], 100 if m == "accuracy" else 1)
            for m in ["effect_mse", "accuracy"]
        }
    x = d.design(d.gold)
    people = d.target(d.correct, np.ones(len(d.form), bool))
    delta = people[:, 1] - people[:, 0]
    sel = x["agrees"].astype(bool)

    def avg(vals):
        return [
            float(np.average(vals[mask], weights=d.weight[mask]))
            for mask in [~sel, sel]
        ]

    actual = {
        k: avg(v)
        for k, v in {
            "observed": delta,
            **x["delta"],
            "mechanism": x["mechanism"],
        }.items()
    }
    return dict(
        group_means=mean,
        measured_vs_forecast=actual,
        scores={k: {q: x[0] for q, x in t.items()} for k, t in score.items()},
        effects=effects,
    )


if __name__ == "__main__":
    Path("simple.json").write_text(
        json.dumps(run(), indent=2, ensure_ascii=False) + "\n"
    )
