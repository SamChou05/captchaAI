"""At a replay reader's first send, which of three proposals is timely?"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from pitch.analyze import clusters, endorsed, estimate, interval, lexical, participants
from pitch.source import menus, read


def design(items, logits):
    all_groups = clusters(items)
    groups = []
    features = []
    send = []
    author = []
    member = []
    turns = []
    for index, (indices, t, choice) in enumerate(menus(items)):
        proposals = [items[i] for i in indices]
        assert len(set(all_groups[list(indices)])) == 1
        groups.append(all_groups[indices[0]])
        send.append(choice)
        turns.append(t)
        # Restore menu order before averaging probabilities across rotations.
        prob = np.mean(
            [np.roll(softmax(logits[index, r]), r) for r in range(3)], axis=0
        )
        prefix = [row["text"] for row in proposals[0]["turns"][:t]]
        x, author_y, member_y = [], [], []
        for p, row in zip(prob, proposals, strict=True):
            a, m, _ = participants(row)
            author_y.append(endorsed(a, t, "now"))
            member_y.append(np.mean([endorsed(c, t, "now") for c in m]))
            text = row["neutralized_ideal_response"]
            x.append(
                [
                    p,
                    lexical(" ".join(prefix), text),
                    lexical(" ".join(prefix[-3:]), text),
                    np.log1p(len(text)),
                ]
            )
        features.append(x)
        author.append(author_y)
        member.append(member_y)
    return tuple(map(np.asarray, (groups, features, send, author, member, turns)))


def choices(groups, x, send):
    trials = 50
    onehot = np.eye(3)
    raw = x[:, :, 0].argmax(1)
    predictions = {
        "random": np.full((len(x), 3), 1 / 3),
        "lexical": onehot[x[:, :, 2].argmax(1)],
        "qwen": onehot[raw],
        "outsider": onehot[send],
        "train_outsider": np.zeros((len(x), 3)),
        "train_qwen": np.zeros((len(x), 3)),
    }
    rng = np.random.default_rng(735)
    width = x.shape[-1]
    for train, test in GroupKFold(5).split(x, groups=groups):
        for _ in range(trials):
            ix = rng.choice(train, 64, replace=False)
            z = x[ix].reshape(-1, width)
            mean = z.mean(0)
            scale = np.maximum(z.std(0), 1e-6)
            z = (z - mean) / scale
            test_x = (x[test].reshape(-1, width) - mean) / scale
            for source in ["outsider", "qwen"]:
                y = predictions[source][ix].ravel()
                p = estimate(z, test_x, y).reshape(-1, 3)
                predictions["train_" + source][test] += onehot[p.argmax(1)]
    for name in ("train_outsider", "train_qwen"):
        predictions[name] /= trials
    return predictions


def report(groups, gold, predictions):
    scores = {k: (p * gold).sum(1) for k, p in predictions.items()}
    means = {k: float(s.mean()) for k, s in scores.items()}
    means["best_possible"] = float(gold.max(1).mean())
    comparisons = {}
    for name, ref in [
        ("outsider", "qwen"),
        ("outsider", "random"),
        ("train_outsider", "qwen"),
        ("train_outsider", "train_qwen"),
    ]:
        comparisons[f"{name}_minus_{ref}"] = interval(
            scores[name] - scores[ref], groups
        )
    delta = scores["train_outsider"] - scores["qwen"]
    return {
        "rates": means,
        "paired": comparisons,
        "affected_menus": int((abs(delta) > 1e-9).sum()),
        "affected_clusters": len(set(groups[abs(delta) > 1e-9])),
    }


def main(folder, margins):
    rows = list(map(json.loads, Path(margins).read_text().splitlines()))
    logits = {(i, r): v for i, r, v in rows}
    assert len(rows) == len(logits) == 306
    groups, x, send, a, m, turns = design(read(folder), logits)
    predictions = choices(groups, x, send)
    out = {
        "n_menus": len(x),
        "n_clusters": len(set(groups)),
        "median_turn": float(np.median(turns)),
        "same_choice": int((x[:, :, 0].argmax(1) == send).sum()),
        "author_window": report(groups, a, predictions),
        "other_members_window": report(groups, m, predictions),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
