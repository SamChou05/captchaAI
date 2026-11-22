"""Exploratory request bootstrap with refitting, plus a fixed-size review queue."""

import numpy as np


def check(request, features, ballots):
    _, group = np.unique(request, return_inverse=True)
    p = group.max() + 1
    n = len(group)
    # Aggregate over possible first ballots. Held-out expectation is the mean of the other ballots.
    n_votes = np.array([len(v) for v in ballots])
    targets = np.zeros((n, n_votes.max()))
    seen = np.zeros_like(targets)
    for i, v in enumerate(ballots):
        seen[i, : len(v)] = v
        targets[i, : len(v)] = (sum(v) - np.asarray(v)) / (len(v) - 1)
    valid = np.arange(n_votes.max()) < n_votes[:, None]
    weight = valid / n_votes[:, None]
    z = np.tile(features[:, None, :], (1, n_votes.max(), 1))
    z = np.concatenate([z, seen[:, :, None]], axis=-1)
    item_xx = np.einsum("ib,ibp,ibq->ipq", weight, z, z)
    item_xy = np.einsum("ib,ibp,ib->ip", weight, z, targets)
    by_request = np.arange(p)[:, None] == group
    xx = np.einsum("ij,jpq->ipq", by_request, item_xx)
    xy = by_request @ item_xy
    penalty = np.eye(xx.shape[-1])
    penalty[0, 0] = 0
    rng = np.random.default_rng(444)
    observations = []
    for j in range(2001):
        freq = (
            np.ones(p, int)
            if j == 0
            else np.bincount(rng.integers(p, size=p), minlength=p)
        )
        weighted_xx = freq[:, None, None] * xx
        weighted_xy = freq[:, None] * xy
        training_xx = weighted_xx.sum(axis=0) - weighted_xx + penalty
        training_xy = weighted_xy.sum(axis=0) - weighted_xy
        unassisted = np.linalg.solve(
            training_xx[:, :-1, :-1], training_xy[:, :-1, None]
        )[..., 0]
        assisted = np.linalg.solve(training_xx, training_xy[..., None])[..., 0]
        auto = np.einsum("ip,ip->i", unassisted[group], features).clip(0, 1)
        with_vote = np.einsum("ip,ibp->ib", assisted[group], z).clip(0, 1)
        choose_human = auto[:, None] >= 0.5
        initial = np.where(choose_human, targets, 1 - targets)
        revised = np.where(with_vote >= 0.5, targets, 1 - targets)
        delta = np.average(
            ((revised - initial) * weight).sum(axis=1), weights=freq[group]
        )
        brier = (with_vote - targets) ** 2 - (auto[:, None] - targets) ** 2
        brier_delta = np.average((brier * weight).sum(axis=1), weights=freq[group])
        # Queue objective: find cases where an independent voter disputes the original auto choice.
        # Roll one random ballot per case; use remaining ballots to estimate queue yield.
        items = np.repeat(np.arange(n), freq[group])
        capacity = len(items) // 4
        risk = np.minimum(auto, 1 - auto)
        queue = items[np.argsort(-risk[items], kind="stable")[:capacity]]
        base_yield = ((1 - initial) * weight).sum(axis=1)[queue].mean()
        updated_risk = np.where(choose_human, 1 - with_vote, with_vote)
        repeats = 20000 if j == 0 else 128
        first = rng.integers(n_votes, size=(repeats, n))[:, items]
        risks = updated_risk[items, first]
        chosen = np.argsort(-risks, axis=1, kind="stable")[:, :capacity]
        heldout = 1 - initial[items, first]
        queue_yield = np.take_along_axis(heldout, chosen, axis=1).mean()
        observations.append(
            (delta, brier_delta, base_yield, queue_yield, queue_yield - base_yield)
        )
    values = np.array(observations)
    return {
        k: {"estimate": est, "ci95_refit": np.percentile(sample, [2.5, 97.5]).tolist()}
        for k, est, sample in zip(
            [
                "selection_gain",
                "brier_delta",
                "queue_automatic_dispute_rate",
                "queue_one_vote_dispute_rate",
                "queue_dispute_rate_delta",
            ],
            values[0],
            values[1:].T,
        )
    }
