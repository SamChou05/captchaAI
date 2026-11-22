"""Compare frozen Gemma readouts trained on matched human and automatic labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from evaluate import load_scores, rerank_metric, triplets
from scipy.linalg import solve
from scipy.special import expit

BUDGETS = (24, 96)
REPEATS = 12
SEED = 507
METRICS = ("intended_brier", "lexical_agreement", "word_brier")


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "emphasis-adobe"))
from inputs import features as specialist_features


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / norm.clip(1e-6)).reshape(-1) / np.sqrt(2.0)


def representations(path, ids, spans):
    word = np.empty((len(ids), 6, 7680), dtype=np.float32)
    answer = np.empty((len(ids), 7680), dtype=np.float32)
    with np.load(path) as hidden:
        for i, key in enumerate(ids):
            states = hidden[key].astype(np.float32)
            answer[i] = normalize(states[:, -1])
            for j, (left, right) in enumerate(spans[i]):
                # Overlapping 40ms tokens for half-open 20ms CTC word spans.
                start = left // 2
                end = (right + 1) // 2
                assert 0 <= start < end < states.shape[1]
                word[i, j] = normalize(states[:, start:end].mean(axis=1))
    word = word.reshape(6 * len(ids), -1)
    return word @ word.T, answer @ answer.T


def predict(kernel, train, test, labels):
    # Dual ridge with lambda=1 and unpenalized intercept.
    square = kernel[np.ix_(train, train)]
    cross = kernel[np.ix_(test, train)]
    offset = square.mean(axis=0)
    square -= offset
    square -= square.mean(axis=1, keepdims=True)
    cross -= offset
    cross -= cross.mean(axis=1, keepdims=True)
    square.flat[:: len(train) + 1] += 1.0
    mean = labels.mean(axis=0)
    weights = solve(square, labels - mean, assume_a="pos")
    return cross @ weights + mean


def calibrated(xtrain, xtest, human):
    # Small shared linear head on specialist probabilities and relative duration.
    train = xtrain.reshape(-1, xtrain.shape[-1])
    test = xtest.reshape(-1, xtest.shape[-1])
    y = human.ravel()
    center = train.mean(axis=0)
    train = train - center
    lhs = train.T @ train + np.eye(train.shape[1])
    weights = solve(lhs, train.T @ (y - y.mean()), assume_a="pos")
    return ((test - center) @ weights + y.mean()).reshape(-1, 6)


def metrics(probs, rates, target):
    i = np.arange(len(probs))
    pick = probs.argmax(axis=1)
    p = probs.clip(0, 1)
    brier = p**2 - 2 * p * rates + rates
    return np.column_stack((brier[i, target], rates[i, pick], brier.mean(axis=1)))


def word_indices(items):
    return (items[:, None] * 6 + np.arange(6)).ravel()


def splits(ids, sentence, panel, rerank):
    groups = triplets(ids) if rerank else np.arange(len(ids))[:, None]
    cohorts = np.sort(panel[groups], axis=1)
    case_sentence = sentence[groups[:, 0]]
    assert np.all(sentence[groups] == case_sentence[:, None])
    for s in np.unique(sentence):
        for p in np.unique(cohorts, axis=0):
            cases = np.flatnonzero((case_sentence == s) & (cohorts == p).all(axis=1))
            if len(cases):
                train = np.flatnonzero((sentence != s) & ~np.isin(panel, p))
                yield train, cases, groups[cases].ravel(), case_sentence


def estimate(values, sentence, draws, names):
    sums = np.stack([values[sentence == s].sum(axis=0) for s in range(8)])
    count = np.bincount(sentence)
    boots = sums[draws].sum(1) / count[draws].sum(1)[:, None]
    intervals = np.percentile(boots, [2.5, 97.5], axis=0).T
    return {
        name: [float(value), *interval.tolist()]
        for name, value, interval in zip(names, values.mean(0), intervals)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--scores", type=Path, default=HERE / "gemma.jsonl.gz")
    parser.add_argument("--joint", type=Path, default=LAB / "emphasis-joint/spec.npz")
    parser.add_argument(
        "--specialists", type=Path, default=LAB / "emphasis-adobe/records.npz"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--rerank", action="store_true", help="Evaluate best of three samples"
    )
    args = parser.parse_args()
    evaluate = rerank_metric if args.rerank else metrics
    labels = ("best_of_three",) if args.rerank else METRICS
    base, _ = load_scores(args.scores)
    with np.load(args.joint) as data:
        ids = data["ids"]
        panel = data["panel"]
        _, sentence = np.unique(data["sentences"], return_inverse=True)
        counts = data["counts"]
        target = data["target"]
    assert len(ids) == 1434 and counts.min() >= 0 and counts.sum(1).min() > 0
    truth = counts / counts.sum(1, keepdims=True)
    rates = truth[:, :6]
    with (
        np.load(args.specialists) as detectors,
        np.load(HERE / "alignment.npz") as alignment,
    ):
        clips = detectors["clip"]
        assert len(clips) == 1440 and np.array_equal(clips, alignment["clip"])
        idx = np.searchsorted(clips, ids)
        assert np.array_equal(clips[idx], ids)
        _, teacher = specialist_features(detectors, strong=True)
        mixture = teacher["tempered"][idx, :6]
        matrix = detectors["empha"][idx]
        whi_raw = detectors["whi"][idx]
        spans = alignment["spans"][idx]
    empha_mean = matrix[:, :, 0]
    whi_prob = expit(whi_raw)
    base_probs = np.array([base[i]["probs"][:6] for i in ids])
    simple = np.stack([whi_prob, empha_mean, matrix[:, :, 3]], axis=-1)
    w_kernel, a_kernel = representations(args.features, ids, spans)
    onehot = np.eye(7, dtype=np.float32)[:, :6]
    pseudo = {
        "intended": onehot[target],
        "whistress_hard": onehot[whi_prob.argmax(axis=1)],
        "emphaclass_hard": onehot[empha_mean.argmax(axis=1)],
        "whistress_soft": whi_prob,
        "emphaclass_soft": empha_mean,
        "tempered_mixture": mixture,
    }
    sources = ["human", *pseudo]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 8, size=(5000, 8))
    results = {}
    for budget in BUDGETS:
        scores = {}
        for pool, cases, test, case_sentence in splits(
            ids, sentence, panel, args.rerank
        ):
            for _ in range(REPEATS):
                train = rng.choice(pool, size=budget, replace=False)
                cdf = truth[train].cumsum(axis=1)
                votes = (cdf < rng.random((budget, 1))).sum(1)
                human = onehot[votes]
                y = np.stack([human, *[v[train] for v in pseudo.values()]], axis=-1)
                y = y.astype(np.float32)
                word_out = predict(
                    w_kernel,
                    word_indices(train),
                    word_indices(test),
                    y.reshape(budget * 6, -1),
                )
                answer_out = predict(a_kernel, train, test, y.reshape(budget, -1))
                models = {
                    "gemma_base": base_probs[test],
                    "specialist_mixture": mixture[test],
                    "whistress_base": whi_prob[test],
                    "emphaclass_base": empha_mean[test],
                    "human_prior": np.broadcast_to(human.mean(axis=0), (len(test), 6)),
                    "human_on_specialists": calibrated(
                        simple[train], simple[test], human
                    ),
                }
                for head, preds in (("word", word_out), ("answer", answer_out)):
                    cols = preds.reshape(len(test), 6, len(sources))
                    for j, source in enumerate(sources):
                        models[f"{head}_{source}"] = cols[:, :, j]
                for name, probs in models.items():
                    if name not in scores:
                        scores[name] = np.zeros((len(case_sentence), len(labels)))
                    scores[name][cases] += (
                        evaluate(probs, rates[test], target[test]) / REPEATS
                    )
        result = {
            "methods": {
                k: estimate(v, case_sentence, draws, labels) for k, v in scores.items()
            }
        }
        for head in ("word_human", "answer_human", "human_on_specialists"):
            result[f"{head}_minus"] = {
                k: estimate(scores[head] - v, case_sentence, draws, labels)
                for k, v in scores.items()
                if k != head
            }
        results[budget] = result
        print(f"Budget {budget} ready", flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
