"""Validated word labels, features and three-take E-VOC groups."""

import collections
from pathlib import Path

import numpy as np
from scipy.special import logit, softmax

NCLASS = 7
ROOT = Path(__file__).resolve().parent


def load(mode="primary"):
    z = dict(np.load(ROOT / "records.npz"))
    valid = z["aligned"] & (z["intended"] >= 0)
    out = {k: v[valid] for k, v in z.items() if k not in ("responses", "cohort")}
    n = len(valid)
    users = len(z["cohort"])
    multiplicity = collections.Counter((c, u) for c, u, _ in z["responses"])
    choices = collections.defaultdict(set)
    for clip, user, label in z["responses"]:
        if label == 8 and mode != "blanks":
            continue
        choices[clip, user].add(label)
    ratings = np.full((n, users), -1, dtype=int)
    for (clip, user), labels in choices.items():
        if len(labels) == 1 and (mode != "strict" or multiplicity[clip, user] == 1):
            ratings[clip, user] = min(6, next(iter(labels)))
    if mode in ("drop_worker", "strict"):
        largest = (ratings >= 0).sum(0).argmax()
        ratings[:, largest] = -1
    if mode == "strict":
        valid &= (ratings >= 0).sum(1) >= 5
        out = {k: v[valid] for k, v in z.items() if k not in ("responses", "cohort")}
    out["ratings"] = ratings[valid]
    out["cohort"] = z["cohort"]
    groups = collections.defaultdict(list)
    for i, x in enumerate(
        zip(out["sentence"], out["model"], out["template"], out["intended"])
    ):
        groups[x].append(i)
    out["groups"] = np.array([g for g in groups.values() if len(g) == 3])
    assert all(len(set(out["sample"][g])) == 3 for g in out["groups"])
    return out


def features(rows, strong=False):
    w = rows["whi"]
    e = rows["empha"]
    e_logits = logit(np.clip(e[:, :, 0], 1e-5, 1 - 1e-5))
    lengths = np.array(
        [[len(v.strip(".,!?")) for v in s.split()] for s in rows["sentence"]]
    )
    duration = e[:, :, 3]
    amp = np.log(e[:, :, 4] + 1e-7)
    normalized_duration = duration / lengths
    n = len(w)

    def slot(x):
        return np.column_stack([x, np.zeros(n)])

    def null(x):
        return np.column_stack([np.zeros((n, 6)), x])

    signals = [
        slot(w),
        slot(e_logits),
        slot(e[:, :, 0]),
        slot(e[:, :, 1]),
        slot(e[:, :, 2]),
        slot(duration),
        slot(normalized_duration),
        slot(amp - amp.mean(1, keepdims=True)),
        slot(rows["pitch"][:, :, 0]),
        slot(rows["pitch"][:, :, 1]),
        slot(lengths),
    ]
    positions = [slot(np.broadcast_to(p, (n, 6))) for p in np.eye(6)[:5]]
    no_word = [null(np.ones(n)), null(rows["cer"]), null(np.log(rows["seconds"]))]
    x = np.stack(signals + positions + no_word, axis=-1)
    # Subtract per-clip mean, which leaves softmax unchanged.
    x -= x.mean(1, keepdims=True)
    assert np.isfinite(x).all()
    preds = {
        "whi": softmax(slot(w), axis=1),
        "empha": softmax(slot(e_logits), axis=1),
        "whi_word": slot(softmax(w, axis=1)),
        "empha_word": slot(softmax(e_logits, axis=1)),
    }
    preds["blend"] = (preds["whi"] + preds["empha"]) / 2
    preds["blend_word"] = (preds["whi_word"] + preds["empha_word"]) / 2
    if strong:
        u = logit(np.clip(rows["nwu"], 1e-5, 1 - 1e-5))
        extra = np.stack([slot(u), slot(rows["nwu"])], axis=-1)
        extra -= extra.mean(1, keepdims=True)
        x = np.concatenate([x, extra], axis=-1)
        preds["nwu"] = softmax(slot(u), axis=1)
        preds["nwu_word"] = slot(softmax(u, axis=1))
        preds["blend3"] = (preds["whi"] + preds["empha"] + preds["nwu"]) / 3
        preds["blend3_word"] = (
            preds["whi_word"] + preds["empha_word"] + preds["nwu_word"]
        ) / 3
        preds["tempered"] = (
            softmax(slot(w / 3), axis=1)
            + softmax(slot(e_logits / 3), axis=1)
            + preds["nwu"]
        ) / 3
    return x, preds


def panel(rows, rng):
    ratings = rows["ratings"]
    cohort = rows["cohort"]
    avail = (ratings >= 0).astype(int)
    total = avail.sum(1)
    for _ in range(5000):
        donor = np.zeros(len(cohort), bool)
        for c in np.unique(cohort):
            ix = np.flatnonzero(cohort == c)
            donor[rng.permutation(ix)[: (len(ix) + rng.integers(2)) // 2]] = True
        count = avail @ donor
        if np.all((count > 0) & (count < total)):
            return donor
    raise RuntimeError("No feasible panel split")


def distribution(ratings):
    counts = np.sum(ratings[:, :, None] == np.arange(7), axis=1)
    return counts / counts.sum(1, keepdims=True)


def fold_masks(rows, hold_model=False):
    script = rows["sentence"]
    model = rows["model"]
    for s in np.unique(script):
        for m in np.unique(model) if hold_model else [None]:
            train = (script != s) & (rows["seconds"] < 3)
            test = script == s
            if hold_model:
                train &= model != m
                test &= model == m
            assert not (train & test).any()
            yield np.flatnonzero(train), np.flatnonzero(test)
