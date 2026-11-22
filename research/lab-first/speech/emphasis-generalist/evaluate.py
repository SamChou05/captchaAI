"""Evaluate zero-shot emphasis choices and a within-generator audio shuffle."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_scores(path):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt") as f:
        rows = list(map(json.loads, f))
    by_id = {r["key"]: r for r in rows}
    assert len(by_id) == len(rows)
    probs = np.array([r["probs"] for r in rows])
    mass = np.exp([r["logprobs"] for r in rows])
    assert probs.shape == mass.shape == (len(rows), 8)
    assert np.allclose(mass / mass.sum(axis=1, keepdims=True), probs, atol=1e-6)
    assert all(r["frames"] > 0 for r in rows)
    return by_id, {
        "n_scored": len(rows),
        "mean_digit_mass": mass.sum(axis=1).mean(),
        "fraction_top_token_valid": np.mean(
            [r["top_token"] in list("12345678") for r in rows]
        ),
        "choices": np.bincount(probs.argmax(axis=1), minlength=8).tolist(),
    }


def agreement_diff(actual, shuffled, groups):
    deltas = actual - shuffled
    samples = np.random.default_rng(1909).integers(0, 8, size=(5000, 8))
    total = np.bincount(groups, weights=deltas)
    n = np.bincount(groups)
    boot = total[samples].sum(axis=1) / n[samples].sum(axis=1)
    return [deltas.mean(), *np.percentile(boot, [2.5, 97.5])]


def triplets(ids):
    batches = defaultdict(list)
    for i, key in enumerate(ids):
        generator, _, rest = key.split("/", 2)
        batches[generator, rest].append(i)
    groups = np.array([g for g in batches.values() if len(g) == 3])
    assert groups.shape == (474, 3)
    return groups


def rerank_metric(probs, rates, target):
    i = np.arange(len(probs))
    selected = probs[i, target].reshape(-1, 3)
    ties = selected == selected.max(axis=1, keepdims=True)
    observed = rates[i, target].reshape(-1, 3)
    return (observed * ties).sum(1, keepdims=True) / ties.sum(1, keepdims=True)


def evaluate(by_id, joint):
    with np.load(joint) as data:
        ids = data["ids"]
        model = data["models"]
        sentence = data["sentences"]
        counts = data["counts"]
        intended = data["target"]
    assert len(ids) == 1434 and all(
        by_id[i]["sentence"] == s for i, s in zip(ids, sentence)
    )
    rates = counts / counts.sum(axis=1, keepdims=True)
    probabilities = np.array([by_id[i]["probs"] for i in ids])
    lexical = probabilities[:, :6].argmax(axis=1)
    pick = np.eye(6)[lexical]
    swap = np.zeros_like(pick)
    for s in np.unique(sentence):
        for m in np.unique(model):
            mask = (sentence == s) & (model == m)
            swap[mask] = (pick[mask].sum(axis=0) - pick[mask]) / (mask.sum() - 1)
    i = np.arange(len(ids))
    heard = rates[i, lexical]
    p = probabilities[i, intended]
    brier = p**2 - 2 * p * rates[i, intended] + rates[i, intended]
    candidates = triplets(ids).ravel()
    reranked = rerank_metric(
        probabilities[candidates], rates[candidates], intended[candidates]
    )
    wrong_audio = (swap * rates[:, :6]).sum(axis=1)
    _, groups = np.unique(sentence, return_inverse=True)
    return {
        "n_evaluated": len(ids),
        "intended_brier": brier.mean(),
        "best_of_three": reranked.mean(),
        "lexical_listener_agreement": heard.mean(),
        "eight_choice_listener_agreement_pooled_nonword": rates[
            i, np.minimum(probabilities.argmax(1), 6)
        ].mean(),
        "lexical_target_recovery": np.mean(lexical == intended),
        "raw_target_recovery": np.mean(probabilities.argmax(1) == intended),
        "shuffled_lexical_listener_agreement": wrong_audio.mean(),
        "paired_audio_gain": agreement_diff(heard, wrong_audio, groups),
        "by_generator": {
            m: {
                "listener_agreement": heard[model == m].mean(),
                "target_recovery": np.mean(lexical[model == m] == intended[model == m]),
            }
            for m in np.unique(model)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    lab = Path(__file__).resolve().parents[2]
    parser.add_argument("--joint", type=Path, default=lab / "emphasis-joint/spec.npz")
    parser.add_argument("--silence", type=Path)
    args = parser.parse_args()
    scores, out = load_scores(args.scores)
    assert len(scores) == 1440
    out.update(evaluate(scores, args.joint))
    if args.silence:
        silent, _ = load_scores(args.silence)
        assert len(silent) == 8
        assert all(r["frames"] == scores[i]["frames"] for i, r in silent.items())
        out["silence_sanity"] = {
            "clips": len(silent),
            "changed_choices": sum(
                int(np.argmax(r["probs"]) != np.argmax(scores[i]["probs"]))
                for i, r in silent.items()
            ),
        }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
