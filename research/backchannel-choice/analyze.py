"""Held-out turn/list transfer from numeric aggregates. Requires NumPy and SciPy."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
DRAWS = 500
BUDGET = 60


def design(data):
    return np.column_stack(
        [
            logit(np.clip(data["maai"], 1e-6, 1 - 1e-6)),
            data["history_logit"],
            data["quiet_fraction"],
        ]
    )


def logistic(x, counts, votes, test):
    """Binomial regression, vectorized over acquisitions. Penalize slopes only."""
    batch, _, d = x.shape
    # Sum of binomial losses + squared slope norm + half a success and
    # half a failure at the feature mean, allowing zero-positive draws.
    beta = np.zeros((batch, d))
    beta[:, 0] = logit((np.sum(counts, axis=1) + 0.5) / (np.sum(votes, axis=1) + 1))
    penalty = np.diag([0] + [2.0] * (d - 1))
    xt = x.swapaxes(1, 2)
    for _ in range(40):
        p = expit((x @ beta[..., None])[..., 0])
        intercept = expit(beta[:, 0])
        gradient = (xt @ (votes * p - counts)[..., None])[..., 0] + beta @ penalty
        gradient[:, 0] += intercept - 0.5
        hessian = xt @ ((votes * p * (1 - p))[..., None] * x) + penalty
        hessian[:, 0, 0] += intercept * (1 - intercept)
        update = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        # Dampen large Newton steps along the gradient's descent direction.
        jump = np.max(abs(x @ update[..., None]), axis=1)
        beta -= update / np.maximum(jump, 1.0)
        if np.max(np.abs(gradient)) < 1.0e-8:
            break
    else:
        raise ValueError("Logistic fit failed to converge")
    return expit(beta @ test.T)


def pooled_offset(source_logits, base_rate, test_logits):
    """Shift raw log odds using only the total hit rate of the sampled windows."""
    low = np.full(len(base_rate), -32.0)
    high = -low
    for _ in range(40):
        mid = (high + low) / 2
        below = expit(source_logits + mid[:, None]).mean(1) < base_rate
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    return expit(test_logits + mid[:, None])


def predict(train, test, counts, available, seed, pilot):
    """Only the source list's forward votes are accepted by the trainer."""
    assert train.shape[0] >= BUDGET and np.all(available >= 5)
    center, scale = train.mean(axis=0), train.std(axis=0)

    def normalized(features):
        return np.column_stack([np.ones(len(features)), (features - center) / scale])

    x, z = normalized(train), normalized(test)
    rng = np.random.default_rng(seed)
    indices = np.array([rng.permutation(len(train))[:BUDGET] for _ in range(DRAWS)])
    # First 60 windows for breadth, first 20 for triplicates, first 12
    # for quintuplicates. Simulate nested samples of individual binary votes
    # without replacement within each window, independently across windows.
    hits = np.zeros(indices.shape, dtype=int)
    out = {"raw": np.broadcast_to(expit(test[:, 0]), (DRAWS, len(z)))}
    prior = np.full(DRAWS, (pilot["hits"] + 0.5) / (pilot["n"] + 1))
    out["pilot_only"] = pooled_offset(train[None, :, 0], prior, test[:, 0])
    for votes in range(1, 6):
        chance = (counts[indices] - hits) / (available[indices] - votes + 1)
        hits += rng.random(chance.shape) < chance
        if votes not in (1, 3, 5):
            continue
        n = BUDGET // votes
        features = x[indices[:, :n]]
        labels = hits[:, :n]
        totals = np.full(labels.shape, votes)
        assert np.all(totals.sum(axis=1) == BUDGET)
        base = (labels.sum(axis=1) + 0.5) / (BUDGET + 1)
        updated = (pilot["hits"] + labels.sum(axis=1) + 0.5) / (pilot["n"] + BUDGET + 1)
        out[f"pilot_updated_{votes}"] = pooled_offset(
            train[None, :, 0], updated, test[:, 0]
        )
        out[f"constant_{votes}"] = np.broadcast_to(base[:, None], (DRAWS, len(z)))
        out[f"pooled_{votes}"] = pooled_offset(
            train[indices[:, :n], 0], base, test[:, 0]
        )
        out[f"calibrated_{votes}"] = logistic(
            features[:, :, :2], labels, totals, z[:, :2]
        )
        out[f"augmented_{votes}"] = logistic(features, labels, totals, z)
        shuffled = rng.permuted(labels, axis=1)
        out[f"shuffled_{votes}"] = logistic(features, shuffled, totals, z)
    for name, d in [("calibrated", 2), ("augmented", 4)]:
        full = logistic(x[None, :, :d], counts[None, :], available[None, :], z[:, :d])
        out[name + "_full"] = np.broadcast_to(full, (DRAWS, len(z)))
    return out


def crossfit(data, pilots):
    features = design(data)
    res = {}
    for k in (0, 1):
        test = data["group"] == k
        train = ~test
        folds = predict(
            features[train],
            features[test],
            data["train_hits"][train],
            data["train_n"][train],
            202610 + k,
            pilots[1 - k],
        )
        for name, p in folds.items():
            if name not in res:
                res[name] = np.empty((DRAWS, len(data)))
            res[name][:, test] = p
    return res


def cluster_weights(data):
    # Conditional interval over held-out turns, stratified by group.
    rng = np.random.default_rng(504)
    w = np.zeros((2000, len(data)), dtype=int)
    for k in (0, 1):
        subset = data["group"] == k
        turns, lookup = np.unique(data["turn"][subset], return_inverse=True)
        n = len(turns)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=len(w))
        w[:, subset] = counts[:, lookup]
    return w / w.sum(axis=1, keepdims=True)


def mean_rank_corr(x, y, group):
    # Average within each evaluation fold, treating tied scores as midranks.
    scores = []
    for k in [0, 1]:
        a = rankdata(x[:, group == k], axis=1)
        b = rankdata(y[group == k])
        a -= a.mean(1)[:, None]
        b -= b.mean()
        den = np.sqrt((a * a).sum(1) * (b * b).sum())
        if np.all(den == 0):
            return None
        scores.append(((a[den > 0] * b).sum(1) / den[den > 0]).mean())
    return float(np.mean(scores))


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def report(data, predictions, target, weights):
    y = data[target] / data["test_n"]
    scores = {}
    losses = {}
    for name, p in predictions.items():
        assert np.all(np.isfinite(p) & (p >= 0) & (p <= 1))
        sq = (p - y) ** 2
        losses[name] = sq
        scores[name] = dict(
            rmse=float(np.sqrt(sq.mean())),
            brier=float(sq.mean() + (y * (1 - y)).mean()),
            mean_prediction=float(p.mean()),
            fold_rmse=[
                float(np.sqrt(sq[:, data["group"] == k].mean())) for k in [0, 1]
            ],
            mean_fold_spearman=mean_rank_corr(p, y, data["group"]),
        )
    comparisons = {}
    pairs = [
        ("pilot_updated_1", "pilot_only"),
        ("calibrated_1", "pilot_only"),
        ("pooled_1", "raw"),
        ("pooled_1", "pooled_5"),
        ("calibrated_1", "pooled_1"),
        ("calibrated_1", "raw"),
        ("calibrated_1", "constant_1"),
        ("augmented_1", "shuffled_1"),
        ("augmented_1", "calibrated_1"),
        ("augmented_3", "calibrated_3"),
        ("augmented_5", "calibrated_5"),
        ("calibrated_1", "calibrated_3"),
        ("calibrated_1", "calibrated_5"),
        ("augmented_1", "augmented_3"),
        ("augmented_1", "augmented_5"),
        ("augmented_full", "calibrated_full"),
    ]
    for lhs, rhs in pairs:
        a, b = losses[lhs], losses[rhs]
        comparisons[f"{lhs} minus {rhs}"] = dict(
            delta_rmse=scores[lhs]["rmse"] - scores[rhs]["rmse"],
            conditional_turn_interval=interval(
                np.sqrt(weights @ a.mean(0)) - np.sqrt(weights @ b.mean(0))
            ),
            draw_spread=interval(np.sqrt(a.mean(1)) - np.sqrt(b.mean(1))),
            draws_lower=float(np.mean(a.mean(1) < b.mean(1))),
        )
    return dict(
        target_mean=float(y.mean()),
        hits=int(np.sum(data[target])),
        scores=scores,
        comparisons=comparisons,
    )


def validate(data):
    assert set(data["group"]) == {0, 1}
    for k in (0, 1):
        subset = data[data["group"] == k]
        assert np.array_equal(np.unique(subset["turn"]), np.arange(28 - k))
        assert (
            len(np.unique(subset["train_n"])) == len(np.unique(subset["test_n"])) == 1
        )
        for turn in np.unique(subset["turn"]):
            starts = np.sort(subset[subset["turn"] == turn]["start_sample"])
            assert np.all(np.diff(starts) >= 144000)
    for key in ["train_hits", "test_hits", "strict_hits", "silero_hits"]:
        n = data["train_n"] if key == "train_hits" else data["test_n"]
        assert np.all((data[key] >= 0) & (data[key] <= n))


def main():
    data = np.genfromtxt(
        ROOT / "windows.csv", delimiter=",", names=True, dtype=None, encoding="ascii"
    )
    validate(data)
    pilots = np.genfromtxt(
        ROOT / "pilot-counts.csv", delimiter=",", names=True, dtype=int
    )
    assert pilots["group"].tolist() == [0, 1]
    pred = crossfit(data, pilots)
    w = cluster_weights(data)
    summary = dict(
        windows=len(data),
        train_votes=int(np.sum(data["train_n"])),
        train_hits=int(np.sum(data["train_hits"])),
        test_votes=int(np.sum(data["test_n"])),
        n_draws=DRAWS,
        votes_per_fit=BUDGET,
        results={
            key: report(data, pred, key, w)
            for key in ["test_hits", "strict_hits", "silero_hits"]
        },
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
