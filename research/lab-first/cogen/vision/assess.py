"""Assess intended-target choices and prediction of human success on shared R4 trials."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
parent = Path(os.environ.get("COGEN_CODE", HERE.parent))
sys.path.insert(0, str(parent))
from evaluate import folds, ridge
from matched import run


def read(file):
    records = [json.loads(l) for l in Path(file).read_text().splitlines()]
    keyed = {r["id"]: r for r in records}
    assert len(keyed) == len(records)
    return keyed


def summarize(target, human, agent):
    h = target == human
    a = target == agent
    return dict(
        n=len(h),
        human_hits=int(h.sum()),
        model_hits=int(a.sum()),
        human_errors_given_model_correct=int((a & ~h).sum()),
        human_errors_given_model_wrong=int((~a & ~h).sum()),
        same_wrong_choice=int(((agent == human) & ~a & ~h).sum()),
    )


def incremental(d, qwen, codex):
    mask = np.isin(d["id"], list(qwen)) & (d["phase"] == 4)
    assert mask.sum() == 128
    ids = d["id"][mask]
    target = d["target"][mask]
    human = d["human"][mask]
    y = (target == human).astype(float)
    v = {k: x[mask] for k, x in zip(d["columns"], d["features"].T)}
    base = v["self_certainty"][:, None]
    c = np.array([codex[k]["choice"] for k in ids])
    p = np.array([qwen[k]["probabilities"] for k in ids])
    assert p.shape == (128, 10) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    q = p.argmax(axis=1)
    assert np.array_equal(q, [qwen[k]["choice"] for k in ids])
    prob = logit(np.clip(p[np.arange(len(ids)), target], 1e-6, 1 - 1e-6))
    extra = np.column_stack([c == target, prob])
    fs = dict(
        specialist=base,
        plus_codex=np.column_stack([base, extra[:, 0]]),
        plus_qwen=np.column_stack([base, prob]),
        plus_both=np.column_stack([base, extra]),
        rich=d["features"][mask],
        rich_both=np.column_stack([d["features"][mask], extra]),
    )
    target_group = d["gt_target"][mask]
    shape = folds(target_group, 5, 1994)
    who = folds(d["listener"][mask], 2, 2216)
    groups, idx = np.unique(target_group, return_inverse=True)
    draw = np.random.default_rng(2312).integers(len(groups), size=(5000, len(groups)))
    losses = {}
    scores = {}
    for key, x in fs.items():
        pred = np.full(len(y), np.nan)
        for i in range(5):
            for j in range(2):
                train = (shape != i) & (who != j)
                test = (shape == i) & (who == j)
                pred[test] = ridge(x[train], y[train], x[test])
        assert np.isfinite(pred).all()
        losses[key] = (np.clip(pred, 0, 1) - y) ** 2
        n = int(y.sum())
        auc = (rankdata(pred)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        scores[key] = dict(
            brier=losses[key].mean(),
            auc=auc,
            misses_in_highest_risk_32=int((1 - y[np.argsort(pred)[:32]]).sum()),
        )
    changes = {}
    for a, b in [
        ("specialist", "plus_codex"),
        ("specialist", "plus_qwen"),
        ("plus_codex", "plus_both"),
        ("rich", "rich_both"),
    ]:
        gain = losses[a] - losses[b]
        values = np.bincount(idx, weights=gain)[draw].sum(1) / np.bincount(idx)[
            draw
        ].sum(1)
        changes[b + " vs " + a] = [gain.mean(), *np.quantile(values, [0.025, 0.975])]
    return dict(
        codex=summarize(target, human, c),
        qwen=summarize(target, human, q),
        specialist_above_half=int((v["self_p"] > 0.5).sum()),
        n_targets=len(groups),
        n_listeners=len(np.unique(d["listener"][mask])),
        models=scores,
        brier_reduction=changes,
    )


def main():
    qwen = read(HERE / "qwen.jsonl")
    codex = read(HERE / "codex.jsonl")
    with np.load(parent / "features.npz") as z:
        d = dict(z)
    res = incremental(d, qwen, codex)
    early = read(HERE / "early.jsonl")
    target = np.array([r["target"] for r in early.values()])
    human = np.array([r["human"] for r in early.values()])
    res["early"] = {
        kind: summarize(target, human, np.array([v[k]["choice"] for k in early]))
        for kind, v in [("qwen", qwen), ("codex", codex)]
    }
    res["transfer_qwen"] = run(d, {k: v["choice"] for k, v in qwen.items()})
    res["transfer_codex"] = run(d, {k: v["choice"] for k, v in codex.items()})
    (HERE / "results.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
