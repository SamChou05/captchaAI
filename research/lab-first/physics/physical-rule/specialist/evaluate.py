"""Evaluate VideoPhy-2 rule/PC outputs and within-prompt changes."""

import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

CLASSES = "YN?"


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    data = {r["id"]: r for r in rows}
    assert len(data) == len(rows)
    return data


def pack(path):
    cohort = read(path)
    flags = read("exposure.jsonl")
    pc = read("published_pc.jsonl")
    with open("targets.jsonl", "w") as f:
        for k, r in cohort.items():
            labels = {
                n: r[n]
                for n in ("id", "split", "pair", "generator", "rule_label", "pc")
            }
            labels.update(flags[k])
            if k in pc:
                labels["published"] = pc[k]["pc_pred"]
            print(json.dumps(labels), file=f)


def arrays(rows):
    ys = np.array([CLASSES.index(r["rule_label"]) for r in rows])
    p = np.array([[r[k] for k in ("p_yes", "p_no", "p_unknown")] for r in rows])
    pc = np.array([r["pc"] for r in rows])
    modes = np.array([r["pc_mode"] for r in rows])
    means = np.array([r["pc_mean"] for r in rows])
    return ys, p, pc, modes, means


def brier(y, p):
    return ((p - np.eye(3)[y]) ** 2).sum(axis=-1)


def auc(positive, score):
    # Rank probability, averaging ties between one positive and one negative.
    diff = score[positive, None] - score[~positive]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def stats(rows):
    y, p, pc, modes, means = arrays(rows)
    pc_probs = np.array([r["pc_probs"] for r in rows])
    assert pc_probs.shape == (len(rows), 5)
    for probs in (p, pc_probs):
        assert np.allclose(probs.sum(1), 1) and np.all(probs >= 0)
    assert np.allclose(pc_probs @ np.arange(1, 6), means) and np.all(
        pc_probs.argmax(1) + 1 == modes
    )
    pred = p.argmax(1)
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    # Keep the prior strictly on the training side of the split.
    count = np.array(
        [[r["rule_train_counts"].get(k, 0) for k in CLASSES] for r in rows]
    )
    prior = count.argmax(1)
    out = {
        "n": len(rows),
        "classes": CLASSES,
        "actual_by_predicted": confusion.tolist(),
        "accuracy": float(np.mean(y == pred)),
        "yes_auc": auc(y == 0, p[:, 0]),
        "always_yes": float(np.mean(y == 0)),
        "rule_brier": float(brier(y, p).mean()),
        "rule_log_loss": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "pc_mae": float(np.abs(means - pc).mean()),
        "pc_rho": float(spearmanr(means, pc).statistic),
        "pc_pearson": float(np.corrcoef(means, pc)[0, 1]),
        "pc_mode_pearson": float(np.corrcoef(modes, pc)[0, 1]),
        "pc_mode_rho": float(spearmanr(modes, pc).statistic),
        "pc_mode_accuracy": float((modes == pc).mean()),
        "answer_mass": {
            field: {
                "mean": float(np.mean([r[field] for r in rows])),
                "min": min(r[field] for r in rows),
            }
            for field in ("rule_mass", "pc_mass")
        },
    }
    if "published" in rows[0]:
        pub = np.array([r["published"] for r in rows])
        out.update(
            published_rho=float(spearmanr(pub, pc).statistic),
            matches_published=int((pub == modes).sum()),
            max_difference_published=int(np.abs(pub - modes).max()),
            exact_rule_prior_accuracy=float((prior == y).mean()),
        )
    return out


def ci(values):
    draws = np.random.default_rng(802).choice(values, (10000, len(values)))
    return [float(values.mean()), *np.quantile(draws.mean(1), [0.025, 0.975]).tolist()]


def pairs(rows):
    rows = sorted(rows, key=lambda r: r["pair"])
    assert set(collections.Counter(r["pair"] for r in rows).values()) == {2}
    y, p, pc, _modes, means = arrays(rows)
    ps = p.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3)
    correct = (p.argmax(1) == y).astype(float)
    swapped = (ps.argmax(1) == y).astype(float)
    axes = {
        "identical_predicted_classes": int((p.argmax(1) == ps.argmax(1)).sum() // 2),
        "mean_abs_yes_gap": float(np.abs(p[:, 0] - ps[:, 0]).mean()),
        "same_rule_swapped_auc": auc(y == 0, ps[:, 0]),
        "actual_minus_swapped_acc": ci((correct - swapped).reshape(-1, 2).mean(1)),
        "actual_minus_swapped_brier": ci(
            (brier(y, p) - brier(y, ps)).reshape(-1, 2).mean(1)
        ),
        "actual_minus_always_yes": ci((correct - (y == 0)).reshape(-1, 2).mean(1)),
    }
    ys = (y == 0).reshape(-1, 2).astype(float)
    scores = pc.reshape(-1, 2)
    cases = {
        "yes_from_rule_score": (ys, p[:, 0]),
        "yes_from_pc_score": (ys, means),
        "pc_from_pc_score": (scores, means),
        "pc_from_rule_score": (scores, p[:, 0]),
        "pc_from_published": (scores, np.array([r["published"] for r in rows])),
    }
    for name, (target, value) in cases.items():
        values = value.reshape(-1, 2)
        tied = values == values.max(1, keepdims=True)
        selected = (target * tied).sum(1) / tied.sum(1)
        delta = target[:, 1] - target[:, 0]
        comparisons = np.sign(delta) * np.sign(values[:, 1] - values[:, 0])
        axes[name] = {
            "pairs": len(target),
            "different": int((delta != 0).sum()),
            "wins": int((comparisons == 1).sum()),
            "ties_on_different": int(((delta != 0) & (comparisons == 0)).sum()),
            "random": float(target.mean()),
            "selected": float(selected.mean()),
            "oracle": float(target.max(1).mean()),
            "gain": ci(selected - target.mean(1)),
        }
    return axes


def evaluate(predictions):
    targets = read("targets.jsonl")
    p = read(predictions)
    test = [{**r, **p[k]} for k, r in targets.items() if r["split"] == "test"]
    assert len(test) == 192 and not any(
        r["url_seen"] or r["caption_seen"] for r in test
    )
    out = {"test": stats(test), "pairs": pairs(test)}
    for flag in ["rule_seen", "generator_seen"]:
        for val in [True, False]:
            group = [r for r in test if r[flag] == val]
            out[f"{flag}_{val}"] = stats(group)
    if set(targets) == set(p):
        train = [{**r, **p[k]} for k, r in targets.items() if r["split"] == "train"]
        assert len(train) == 128 and all(r["url_rule_seen"] for r in train)
        out["train_exposed"] = stats(train)
    else:
        assert set(p) == {r["id"] for r in test}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "pack":
        pack(sys.argv[2])
    else:
        report = evaluate(sys.argv[1] if len(sys.argv) > 1 else "predictions.jsonl")
        print(json.dumps(report, indent=2, allow_nan=False))
