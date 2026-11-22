"""Use one choice on other panels to rank two storyboard drafts in a new scene."""

import csv
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare import contrasts, keep_others, panel_scores, view


def matched(path):
    with path.open() as f:
        entries = list(csv.DictReader(f))
    eligible = np.array([int(r["target"]) for r in entries])
    previous = np.array([int(r["row"]) for r in entries])
    observer = np.zeros((len(entries), 4))
    for i, entry in enumerate(entries):
        assert sorted(entry["order"]) == list("0123") and sorted(
            entry["ranking"]
        ) == list("ABCD")
        for p, letter in enumerate(entry["ranking"]):
            index = int(entry["order"]["ABCD".index(letter)])
            observer[i, index] = 4 - p
    return eligible, previous, observer


def make(bank, current, earlier, observer, panel, context=None):
    origin = bank["origin"]
    seed = origin.argmax(-1)
    assert np.array_equal(seed[current], seed[earlier])
    assert np.array_equal(bank["groups"][current], bank["groups"][earlier])
    assert np.all(current != earlier)
    _, labels, readers = view(bank, panel, "independent")
    names = ["equal", "clip", "dino3"]
    methods = {k: contrasts(readers[k][current]) for k in names}
    visual = []
    for name in names:
        available = readers[name]
        grid_means = {}
        for group, s in set(zip(bank["groups"][current], seed[current])):
            related = (bank["groups"] == group) & (seed == s)
            grid_means[group, s] = available[related].mean(0)
        many = np.array([grid_means[bank["groups"][i], seed[i]] for i in current])
        visual.extend(
            [
                contrasts(available[current]),
                contrasts(available[earlier]),
                contrasts(many),
            ]
        )
    visual = np.stack(visual, axis=-1)
    grids = np.repeat(np.eye(4)[None], len(current), axis=0)
    slots = contrasts(keep_others(grids, origin[current]))
    visual = np.concatenate([visual, slots], axis=-1)
    truth = contrasts(labels)
    sign = np.sign(truth[earlier])
    y = np.sign(truth[current])
    predictors = {
        "visual": visual,
        "visual_human": np.concatenate([visual, sign[:, :, None]], -1),
    }
    methods["one_human"] = sign
    if observer is not None:
        codex = contrasts(readers["codex"][current])
        prior = contrasts(keep_others(observer, origin[earlier]))
        methods["codex"] = codex
        methods["specialist"] = contrasts(readers["specialist"][current])
        methods["one_model"] = np.sign(prior)
        methods["earlier_dino"] = contrasts(readers["dino3"][earlier])
        margin = contrasts(keep_others(context[current], origin[current]))
        assert np.isfinite(margin).all()
        methods["context"] = margin
        features = np.concatenate(
            [
                visual,
                codex[:, :, None],
                prior[:, :, None],
                np.sign(prior)[:, :, None],
                margin[:, :, None],
            ],
            -1,
        )
        predictors["all_model"] = features
        predictors["all_plus_human"] = np.concatenate([features, sign[:, :, None]], -1)
    return y, predictors, methods


def predict(features, y, train, test):
    d = features.shape[-1]
    x = features[train].reshape(-1, d)
    scale = np.sqrt((x * x).mean(0)).clip(1e-8)
    x = x / scale
    labels = y[train].ravel()
    coef = np.linalg.solve(x.T @ x + 10 * np.eye(d), x.T @ labels)
    return (features[test] / scale) @ coef


def compare(d, groups):
    unique, idx = np.unique(groups, return_inverse=True)
    n = len(unique)
    sums = np.bincount(idx, weights=d)
    freq = np.bincount(idx)
    draws = np.random.default_rng(683).integers(n, size=(5000, n))
    delta = sums[draws].sum(1) / freq[draws].sum(1)
    return np.round(
        100 * np.r_[d.mean(), np.quantile(delta, [0.025, 0.975])], 3
    ).tolist()


def evaluate(bank, current, values, mode):
    y, x, auto = values
    groups = bank["theme"][current]
    levels = np.array(
        [
            int.from_bytes(hashlib.sha256(f"panel-v1:{s}".encode()).digest()[:2], "big")
            % 5
            for s in groups
        ]
    )
    subset = bank["partition"][current]
    targets = subset == "test" if mode == "test" else np.ones(len(y), dtype=bool)
    pred = dict(auto)
    for name, data in x.items():
        out = np.zeros_like(y, dtype=float)
        if mode == "cv":
            for split in np.unique(levels):
                keep = levels == split
                out[keep] = predict(data, y, ~keep, keep)
        else:
            out[targets] = predict(data, y, subset == "train", targets)
        pred[name] = out
    comparators = [("visual_human", "visual")]
    if "all_model" in x:
        comparators.extend(
            [
                ("all_plus_human", "all_model"),
                ("all_plus_human", "context"),
                ("one_human", "one_model"),
                ("one_human", "context"),
            ]
        )
    folder = bank["groups"][current][targets]
    folders = np.unique(folder)
    theme = groups[targets]
    g = np.array([theme[folder == f][0] for f in folders])

    def macro(v):
        scores = (1 + y[targets] * np.sign(v[targets])).mean(-1) / 2
        return np.array([scores[folder == f].mean() for f in folders])

    metrics = {k: macro(v) for k, v in pred.items()}
    return {
        "n": int(targets.sum()),
        "unique_queries": len(np.unique(current[targets])),
        "folders": len(g),
        "themes": len(np.unique(g)),
        "accuracy": {k: round(float(100 * v.mean()), 3) for k, v in metrics.items()},
        "pp": {
            f"{a} minus {b}": compare(metrics[a] - metrics[b], g)
            for a, b in comparators
        },
    }


def sensitivity(values, groups):
    """Check the stability of the human increment under 100 theme partitions."""
    y, x, methods = values
    _, index = np.unique(groups, return_inverse=True)
    diff = np.zeros((100, *y.shape))
    rng = np.random.default_rng(761)
    names = ["all_model", "all_plus_human"]
    for i in range(100):
        folds = (rng.permutation(index.max() + 1) % 5)[index]
        for k in range(5):
            mask = folds == k
            scores = [np.sign(predict(x[name], y, ~mask, mask)) for name in names]
            diff[i, mask] = (scores[1] - scores[0]) * y[mask] / 2
    delta = diff.mean(0)
    select = np.sign(methods["earlier_dino"]) != methods["one_model"]
    cluster = np.broadcast_to(groups[:, None], select.shape)
    gain = np.where(select, delta, 0).mean(-1)
    return {
        "mean_pp": compare(delta.mean(-1), groups),
        "split_range_90pct": (
            100 * np.quantile(diff.mean((1, 2)), [0.05, 0.95])
        ).tolist(),
        "disagreement_duels": int(select.sum()),
        "gain_on_disagreement": compare(delta[select], cluster[select]),
        "targeted_gain_all": compare(gain, groups),
        "targeted_vs_uniform": compare(gain - select.mean() * delta.mean(-1), groups),
    }


def all_match(bank):
    groups = bank["groups"]
    seeds = bank["origin"].argmax(-1)
    files = [set(row) for row in bank["files"]]
    current = []
    earlier = []
    for i in range(len(groups)):
        eligible = np.flatnonzero((groups == groups[i]) & (seeds == seeds[i]))
        for k in eligible:
            if not files[k] & files[i]:
                current.append(i)
                earlier.append(k)
    return np.array(current), np.array(earlier)


def wrong_ref(bank, current, earlier):
    """Hold the pilot candidates fixed, using an alternative reference from the otherwise unused draft."""

    match = {
        (f, *row): i for i, (f, row) in enumerate(zip(bank["groups"], bank["files"]))
    }
    results = []
    groups = []
    ids = []
    for i, j in zip(current, earlier):
        ref = bank["origin"][i].argmax()
        prev, candidates = bank["files"][j, 0], bank["files"][j, 1:]
        for left, right in combinations(np.flatnonzero(~bank["origin"][i]), 2):
            other = ({0, 1, 2, 3} - {ref, left, right}).pop()
            alt = str(other) + prev[1:]
            idx = match.get((bank["groups"][j], alt, *candidates))
            if idx is None:
                continue
            truth, right_ref, wrong = (
                bank["y"][r, left] > bank["y"][r, right] for r in (i, j, idx)
            )
            results.append([float(right_ref == truth), float(wrong == truth)])
            groups.append(bank["theme"][i])
            ids.append(bank["groups"][i])
    if not results:
        return {}
    items = np.asarray(results)
    scenes = np.asarray(ids)
    themes = np.asarray(groups)
    folders = np.unique(scenes)
    values = np.asarray([items[scenes == k].mean(0) for k in folders])
    cluster = np.asarray([themes[scenes == k][0] for k in folders])
    return {
        "pairs": len(ids),
        "stories": len(folders),
        "same_vs_other": np.round(values.mean(0) * 100, 3).tolist(),
        "gain": compare(values[:, 0] - values[:, 1], cluster),
    }


def main():
    data = dict(np.load(HERE / "bank.npz"))
    panel, jurors = panel_scores(len(data["x"]), HERE / "specialist.jsonl")
    current, earlier, observer = matched(HERE / "other-panels.csv")
    assert panel[current].all() and len(set(current)) == 72
    assert not any(
        set(data["files"][i]) & set(data["files"][j]) for i, j in zip(current, earlier)
    )
    context = np.full_like(jurors["codex"], np.nan)
    with (HERE / "context.csv").open() as f:
        for row in csv.DictReader(f):
            for rank, letter in enumerate(row["ranking"]):
                pos = int(row["order"]["ABC".index(letter)])
                context[int(row["row"]), pos] = 3 - rank
    results = {}
    early, late = all_match(data)
    for kind, cur, prior, extra in [
        ("panel", current, earlier, observer),
        ("all", early, late, None),
    ]:
        values = make(data, cur, prior, extra, jurors, context)
        results[kind] = {k: evaluate(data, cur, values, k) for k in ["cv", "test"]}
        if "all_model" in values[1]:
            results[kind]["sensitivity"] = sensitivity(values, data["theme"][cur])
            # PaCo's training includes this imagery. Keep this diagnostic separate.
            truth, predictors, scores = values
            feature = scores["specialist"][:, :, None]
            augmented = {
                key: np.concatenate([predictors[key], feature], axis=-1)
                for key in ("all_model", "all_plus_human")
            }
            results[kind]["sensitivity_with_specialist"] = sensitivity(
                (truth, augmented, scores), data["theme"][cur]
            )
        results[kind]["wrong_ref"] = wrong_ref(data, cur, prior)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
