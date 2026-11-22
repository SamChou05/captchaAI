"""Build a teacher without sharing evaluation clips, target clips, or target raters."""

import numpy as np
import torch
from contrastive import embed, fit
from learn import basis, getdata, group, labels, matrices


def pools(data):
    acquisition, rest = [], []
    for g in group(data):
        first = {}
        for vote in g:
            first.setdefault(vote[4], vote)
        votes = np.array(list(first.values()))
        (acquisition if len(votes) >= 3 else rest).append(votes)
    assert len(acquisition) == 466
    return acquisition, rest


def run():
    torch.set_num_threads(2)
    _, trials, raw, _tr, te, _ = getdata()
    del raw["human"]
    acquisition, rest = pools(trials["train"])
    history = np.concatenate(rest)
    order = np.random.default_rng(33191).permutation(len(acquisition))
    targets = np.array([g[0] for g in acquisition])
    prediction = np.zeros((len(order), 3))
    sizes = np.zeros(len(order), int)
    for start in range(0, len(order), 12):
        ind = order[start : start + 12]
        records = np.concatenate([acquisition[i] for i in ind])
        present = np.unique(records[:, :3])
        people = np.unique(records[:, 4])
        keep = ~np.isin(history[:, :3], present).any(axis=1) & ~np.isin(
            history[:, 4], people
        )
        training = history[keep]
        seen = np.unique(training[:, :3]).astype(int)
        assert not np.isin(training[:, 4], people).any()
        assert not np.isin(seen, np.r_[present, te]).any()
        sim, _, _ = basis(raw, seen)
        x = embed(sim["ensemble"], seen)
        target = matrices(targets[ind])
        scores = fit(x, matrices(training), labels(training))[target] / 0.25
        prediction[ind] = scores
        sizes[ind] = len(training)
    assert np.isfinite(prediction).all() and sizes.min() > 0
    np.savez_compressed(
        "transfer/teacher.npz", targets=targets[:, :3], logits=prediction, sizes=sizes
    )
    print(len(history), sizes.min(), sizes.max())


if __name__ == "__main__":
    run()
