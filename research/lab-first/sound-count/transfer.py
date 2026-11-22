"""Fit on 16 or 64 clip judgments, then choose between takes of fresh prompts."""

import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analyze import inputs


def experiment(data, features, generators, budget):
    test = data[data["in AudioCaps"] == "test"]
    train = data[
        (data["in AudioCaps"] == "train") & ~data.listener_id.isin(test.listener_id)
    ]
    assert not set(test.text) & set(train.text)
    votes = train.groupby("wavname").score.apply(lambda x: (x >= 8).to_numpy())
    x = features.loc[votes.index, [*generators, "omni"]].to_numpy()
    ids = votes.index.str.split("/").str[1].to_numpy()
    auto = features.loc[votes.index, "omni_high"].to_numpy()
    names = test.sort_values(["text", "wavname"]).wavname.unique()
    x_test = features.loc[names, [*generators, "omni"]].to_numpy()
    rating = test.groupby("wavname").score.mean().loc[names].to_numpy().reshape(-1, 2)
    high = (
        test.assign(high=test.score >= 8)
        .groupby("wavname")
        .high.mean()
        .loc[names]
        .to_numpy()
    )
    rng = np.random.default_rng(456)
    labels = ["listener", "shuffled_within_generator", "qwen_soft", "generator_only"]
    bags = {metric: [] for metric in ["brier", "order"]}
    for _ in range(200):
        idx = rng.choice(len(votes), size=budget, replace=False)
        human = np.array([rng.choice(values) for values in votes.iloc[idx]], float)
        perm = human.copy()
        for gen in generators:
            mask = ids[idx] == gen
            perm[mask] = rng.permutation(human[mask])
        scaler = StandardScaler().fit(x[idx])
        source = scaler.transform(x[idx])
        target = scaler.transform(x_test)
        preds = (
            Ridge(alpha=10)
            .fit(source, np.column_stack([human, perm, auto[idx]]))
            .predict(target)
        )
        prior = Ridge(alpha=10).fit(source[:, :-1], human).predict(target[:, :-1])
        preds = np.column_stack([preds, prior])
        p = preds.clip(0, 1)
        brier = p * p + (1 - 2 * p) * high[:, None]
        bags["brier"].append(brier.reshape(-1, 2, len(labels)).mean(1))
        score = preds.reshape(-1, 2, len(labels))
        tied = score == score.max(axis=1, keepdims=True)
        bags["order"].append((tied * rating[:, :, None]).sum(axis=1) / tied.sum(axis=1))
    results = {}
    index = rng.integers(len(rating), size=(10000, len(rating)))
    for metric, raw in bags.items():
        means = np.mean(raw, axis=0)
        delta = means[:, [0]] - means[:, 1:]
        bounds = np.quantile(delta[index].mean(1), [0.025, 0.975], axis=0)
        results[metric] = {
            "scores": dict(zip(labels, means.mean(axis=0).tolist(), strict=True)),
            "listener_minus": dict(
                zip(
                    labels[1:],
                    np.vstack([delta.mean(0), bounds]).T.tolist(),
                    strict=True,
                )
            ),
        }
    return results


if __name__ == "__main__":
    data, _, features, _, generators = inputs()
    print(
        json.dumps(
            {n: experiment(data, features, generators, n) for n in [16, 64]}, indent=2
        )
    )
