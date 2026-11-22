"""Compare out-of-fold and WorldReward-trained motion classifiers on ACaM."""

import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import hypergeom
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).parent))
from cohort import AXES, RELATED, gold, sample, table, world_train

HERE = Path(__file__).parent


def model():
    return ExtraTreesClassifier(
        n_estimators=120,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=728,
        n_jobs=1,
    )


def fit_oof(x, y, fold, keep=None):
    if keep is None:
        keep = np.ones(len(y), bool)
    out = np.zeros((len(y), int(y.max()) + 1))
    for j in range(5):
        fit = (fold != j) & keep
        test = fold == j
        m = model().fit(x[fit], y[fit])
        out[np.ix_(test, m.classes_)] = m.predict_proba(x[test])
    return out


def group_data(directory, questions):
    feats = sorted(table(directory / "flow.jsonl"), key=lambda r: r["id"])
    assert len(feats) == len(questions) == 1179
    groups = np.arange(len(feats))
    for i, j in RELATED:
        groups[groups == groups[i]] = groups[j]
    folds = np.array(
        [
            int.from_bytes(
                hashlib.sha256(("acam-oof:" + str(i)).encode()).digest()[:4], "big"
            )
            % 5
            for i in groups
        ]
    )
    vocab = sorted(
        set(itertools.chain.from_iterable(r["options"].values() for r in questions))
    )
    assert len(vocab) == 17, vocab
    options = np.array(
        [[vocab.index(c) for c in r["options"].values()] for r in questions]
    )
    truth = np.array([vocab.index(gold(o)) for o in questions])
    isaxis = np.isin(vocab, AXES)
    slots = [np.asarray(r["slots"]) for r in feats]
    return folds, vocab, options, truth, isaxis, slots, feats


def flow_features(slots):
    return np.concatenate(
        (np.mean(slots, axis=0), np.median(slots, axis=0), np.std(slots, axis=0))
    )


def pose_features(frames, times):
    a = np.asarray(frames)
    rotations = Rotation.from_quat(a[:, 3:7])
    t = rotations[:-1].inv().apply(np.diff(a[:, :3], axis=0)) * 100
    r = (rotations[:-1].inv() * rotations[1:]).as_rotvec(degrees=True)
    f = np.rad2deg(np.diff(a[:, 7:], axis=0))
    motions = np.column_stack((t, r, f)) / np.maximum(1e-3, np.diff(times))[:, None]
    mean = motions.mean(0)
    return np.r_[
        mean,
        np.median(motions, axis=0),
        motions.std(0),
        motions[0],
        motions[-1],
        mean / (0.01 + np.linalg.norm(mean)),
    ]


def training(directory, root):
    poses = np.asarray(np.load(directory / "world_poses.npy"), np.float64)
    stored = {
        (r["pair_id"], r["side"]): r["features"][:4]
        for r in table(root / "flow/slots.jsonl")
    }
    train = list(world_train(root / "worldreward"))
    times = np.array([0, 6, 12, 19, 25, 31]) / 15
    labels = [r[-1] for r in train]
    f = np.stack(
        [
            flow_features(np.array(stored[key, side], np.float32))
            for key, side, _, _ in train
        ]
    )
    p = np.stack([pose_features(a, times) for a in poses])
    return labels, f, p


def apply(train, y, test, fold, mask):
    if fold is not None:
        return fit_oof(train, y, fold, mask)
    classifier = model().fit(train, y)
    probs = np.zeros((len(test), 17))
    probs[:, classifier.classes_] = classifier.predict_proba(test)
    return probs


def main(directory, root):
    questions = table(directory / "syn_video_test.jsonl")
    fold, vocab, options, truth, isaxis, slots, meta = group_data(directory, questions)
    eligible = isaxis[truth]
    rotation = np.isin(vocab, AXES[4:] + ["Roll clockwise", "Roll counterclockwise"])[
        truth
    ]
    translation = np.isin(vocab, AXES[:4] + ["Boom up", "Boom down"])[truth]
    duration = np.array([r["nframes"] / r["fps"] for r in meta])
    native = np.array([r["fps"] for r in meta])
    endframe = np.array([r["nframes"] for r in meta]) - 1
    reader = sample(questions)
    subsets = {
        "all": np.ones(len(truth), bool),
        "rotation": rotation,
        "translation": translation,
        "axis": eligible,
        "short": eligible & (duration <= 2.4),
        "reader": np.isin(np.arange(len(truth)), reader),
    }
    answers = list(csv.reader((HERE / "answers.csv").open()))
    assert [i for i, a in answers] == [f"Q{j+1:02d}" for j in range(64)]
    guess = options[reader, [ord(a) - 65 for _, a in answers]]
    correct = int((guess == truth[reader]).sum())
    feasible = [
        k
        for k in range(587)
        if hypergeom.sf(correct - 1, 586, k, 64) >= 0.025
        and hypergeom.cdf(correct, 586, k, 64) >= 0.025
    ]
    report = {
        "counts": {k: int(a.sum()) for k, a in subsets.items()},
        "reader": {
            "n": 64,
            "correct": correct,
            "ci": [min(feasible) / 586, max(feasible) / 586],
            "p": hypergeom.sf(63 - correct, 586, 17, 64),
        },
    }
    poses = np.load(directory / "acam_poses.npy")
    labels, wf, wp = training(directory, root)
    wy = np.array([vocab.index(a) for a in labels])
    offered = np.eye(17, dtype=bool)[options].any(1)
    predictions = {}
    for section, j, n, end in [
        ("prefix", 1, 4, np.minimum(endframe, (native * 31 / 15).round())),
        ("full", 0, None, endframe),
    ]:
        f = np.stack([flow_features(s[:n]) for s in slots])
        times = np.rint(np.linspace(0, end, 8).T) / native[:, None]
        p = np.stack([pose_features(a, t) for a, t in zip(poses[:, j], times)])
        for regime, tf, tp, ty, splits, mask in [
            ("all17", f, p, truth, fold, None),
            ("axis8", f, p, truth, fold, eligible),
            ("world8", wf, wp, wy, None, None),
        ]:
            pf = apply(tf, ty, f, splits, mask)
            pp = apply(tp, ty, p, splits, mask)
            both = apply(np.hstack([tf, tp]), ty, np.hstack([f, p]), splits, mask)
            for name, prob in [
                ("flow", pf),
                ("pose", pp),
                ("ensemble", (pf + pp) / 2),
                ("joint", both),
            ]:
                key = f"{section}_{regime}_{name}"
                free = prob.argmax(1)
                mcq = np.where(offered, prob, -1).argmax(1)
                predictions[key] = mcq
                obj = {k: int(sum((truth == mcq)[m])) for k, m in subsets.items()}
                obj["axis_free"] = int(sum((truth == free)[eligible]))
                obj["reader_both_miss"] = int(
                    ((truth[reader] != guess) & (truth[reader] != mcq[reader])).sum()
                )
                report[key] = obj
    np.savez_compressed(directory / "predicted.npz", **predictions)
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("root", type=Path)
    opt = p.parse_args()
    main(opt.directory, opt.root)
