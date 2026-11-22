"""Compare one preference extracted from each ranking with automated teachers."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def panel_scores(n, path):
    with (ROOT / "readings.csv").open() as f:
        records = list(csv.DictReader(f))
    ids = np.array([int(r["row"]) for r in records])
    model = np.full((n, 4), np.nan)
    for row, idx in zip(records, ids):
        assert sorted(row["ranking"]) == list("ABCD") and sorted(row["order"]) == list(
            "0123"
        )
        for rank, letter in enumerate(row["ranking"]):
            pos = int(row["order"]["ABCD".index(letter)])
            model[idx, pos] = 4 - rank
    specialist = np.full((n, 4), np.nan)
    answers = list(map(json.loads, path.read_text().splitlines()))
    assert len(answers) == len(records) == len(set(ids)) == 136
    for r in answers:
        specialist[r["row"]] = r["p"]
    assert np.isfinite(specialist[ids]).all()
    return np.isfinite(model[:, 0]), {"codex": model, "specialist": specialist}


def keep_others(values, co_generated):
    return values[~co_generated].reshape(len(values), 3, *values.shape[2:])


def contrasts(values):
    left, right = np.triu_indices(values.shape[1], k=1)
    return values[:, left] - values[:, right]


def score(model, labels):
    """Accuracy for the top candidate and for an unordered pair. Split ties."""
    best = np.isclose(model, model.max(axis=1, keepdims=True), atol=1e-9, rtol=0)
    top = (best & (labels == labels.max(1, keepdims=True))).sum(1) / best.sum(1)
    pair = (1 + np.sign(contrasts(model)) * np.sign(contrasts(labels))).mean(1) * 0.5
    return np.stack([top, pair], axis=-1)


def weight(groups):
    _, idx = np.unique(groups, return_inverse=True)
    matrix = np.eye(idx.max() + 1)[idx].T
    return matrix / matrix.sum(1, keepdims=True)


def fit(x, y):
    return np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[-1]), x.T @ y)


def view(bank, panel, mode):
    same = bank["origin"]
    features = bank["x"].astype(float)
    train = bank["partition"] == "train"
    centered = features - features.mean(1, keepdims=True)
    scale = centered[train].std((0, 1)).clip(1e-8)
    x = features / scale
    n = x.shape[-1]
    coefficients = fit((centered[train] / scale).reshape(-1, n), same[train].ravel())
    y = bank["y"]
    readers = {name: x[:, :, j] for j, name in enumerate(bank["names"])}
    readers.update(
        {
            "equal": x.mean(-1),
            "provenance": x @ coefficients,
            "known_provenance": same.astype(int),
            "ordered_lookup": bank["lookup"],
            "lookup": bank["lookup"] + bank["reversed_lookup"],
            **panel,
        }
    )
    if mode == "independent":
        x = keep_others(x, same)
        y = keep_others(y, same)
        readers = {k: keep_others(v, same) for k, v in readers.items()}
    return x, y, readers


def gain(d):
    n = len(d)
    draws = np.random.default_rng(188).integers(n, size=(5000, n))
    ci = np.quantile(d[draws].mean(1), [0.025, 0.975], axis=0)
    return np.round(100 * np.vstack((d.mean(0), ci)), 3).tolist()


def report(bank, mask, metrics, pairs=()):
    return {
        "n": int(mask.sum()),
        "folders": len(np.unique(bank["groups"][mask])),
        "themes": len(np.unique(bank["theme"][mask])),
        "scores": {
            k: np.round(v.mean(0) * 100, 3).tolist() for k, v in metrics.items()
        },
        "differences": {
            f"{a} minus {b}": gain(metrics[a] - metrics[b]) for a, b in pairs
        },
    }


def learn(bank, values, subset, draws, panel_indices=None):
    x, y, readers = values
    target = bank["partition"] == subset
    w = weight(bank["groups"][target])

    def evaluate(pred):
        return w @ score(pred, y[target])

    truth = np.sign(contrasts(y))
    panel = panel_indices is not None
    train = bank["partition"] == "train"
    if panel:
        train = train & panel_indices
    train = np.flatnonzero(train)
    assert len(train) >= 64
    auto = ["dino3", "codex", "specialist"] if panel else ["dino3"]
    targets = {name: np.sign(contrasts(readers[name])) for name in auto}
    targets["human"] = truth
    best = contrasts((y == y.max(1, keepdims=True)).astype(int))
    features = contrasts(x)
    measures = {
        name: evaluate(v[target])
        for name, v in readers.items()
        if name not in ("codex", "specialist")
    }
    rng = np.random.default_rng(1182)
    for _ in range(draws):
        order = rng.permutation(train)
        duel = rng.integers(features.shape[1], size=256)
        for k in (16, 64, 256):
            if k > len(train):
                continue
            i, j = order[:k], duel[:k]
            labels = best[i]
            selected = labels != 0
            weights = {
                name: fit(features[i, j], label[i, j])
                for name, label in targets.items()
            }
            weights["top"] = fit(features[i][selected], labels[selected])
            weights["full"] = fit(
                features[i].reshape(-1, x.shape[-1]), truth[i].ravel()
            )
            for name, coef in weights.items():
                method = f"{name}_{k}"
                measures[method] = (
                    measures.get(method, 0) + evaluate(x[target] @ coef) / draws
                )
    pairs = [
        ("human_64", b)
        for b in ["dino3", "equal", "full_64", *(n + "_64" for n in auto)]
    ]
    return report(bank, target, measures, pairs)


def direct(bank, values, mask):
    _, y, readers = values
    weights = weight(bank["groups"][mask])
    metrics = {name: weights @ score(v[mask], y[mask]) for name, v in readers.items()}
    return report(
        bank,
        mask,
        metrics,
        [("codex", "dino3"), ("specialist", "dino3"), ("codex", "specialist")],
    )


def unseen_edges(values, mask):
    """Retain candidate comparisons whose two reference–image edges are both unseen."""
    _, y, readers = values
    a, b = np.triu_indices(y.shape[1], k=1)
    seen = readers["lookup"][mask] != 0
    keep = ~seen[:, a] & ~seen[:, b]
    gold = np.sign(contrasts(y[mask]))
    names = ["dino3", "codex", "specialist", "equal"]
    return {
        "pairwise_n": int(keep.sum()),
        "n_rows": int(keep.any(1).sum()),
        "micro_agreement": {
            n: round(
                float(
                    50
                    * (1 + (np.sign(contrasts(readers[n][mask])) * gold)[keep].mean())
                ),
                3,
            )
            for n in names
        },
    }


def audit(bank):
    used = bank["image_seen"]
    ordered = bank["lookup"]
    seen = (ordered + bank["reversed_lookup"]) != 0
    y = bank["y"]
    return {
        "distinct_benchmark_pngs": int(bank["n_pngs"]),
        "exact_pngs_in_reward_training": int(bank["matching_pngs"]),
        "ranks_reusing_all_five_images": int(used.all(1).sum()),
        "ranks_reusing_at_least_one": int(used.any(1).sum()),
        "same_order_edges": int(np.count_nonzero(ordered)),
        "same_or_reversed_edges": int(seen.sum()),
        "ranks_reusing_exact_edge": int(seen.any(1).sum()),
        "ranks_reusing_ordered_edge": int((ordered != 0).any(1).sum()),
        "ordered_top_positive": int(((y == 4) & (ordered == 1)).sum()),
        "ordered_bottom_negative": int(((y == 1) & (ordered == -1)).sum()),
        "co_generated_top": int(((y == 4) & bank["origin"]).sum()),
    }


def run(bank, paco, draws):
    panel, jurors = panel_scores(len(bank["x"]), paco)
    assert len(np.unique(bank["groups"][panel])) == 136
    result = {"audit": audit(bank), "draws": draws}
    source = bank["origin"][panel].astype(int)
    choices = {"human": bank["y"], **jurors}
    result["audit"]["panel_provenance_key"] = {
        name: float(score(values[panel], source)[:, 0].sum())
        for name, values in choices.items()
    }
    test = bank["partition"] == "test"
    for mode in ("independent", "all"):
        values = view(bank, jurors, mode)
        result[mode] = {
            "dev": learn(bank, values, "dev", draws),
            "test": learn(bank, values, "test", draws),
            "panel_train": learn(bank, values, "test", draws, panel),
            "panel_direct": direct(bank, values, panel),
            "panel_direct_test": direct(bank, values, panel & test),
            "unseen_edges": unseen_edges(values, panel),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specialist", type=Path, default=ROOT / "specialist.jsonl")
    parser.add_argument("--bank", type=Path, default=ROOT / "bank.npz")
    parser.add_argument("--draws", type=int, default=100)
    args = parser.parse_args()
    print(
        json.dumps(run(dict(np.load(args.bank)), args.specialist, args.draws), indent=2)
    )
