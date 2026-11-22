"""Test whether three listener choices per axis improve the wording selected for others."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wording import SOURCE, cases, summarize


def forecasts():
    out = defaultdict(dict)
    with Path(__file__).with_name("word-forecasts.csv").open() as f:
        for r in csv.DictReader(f):
            out[r["arm"], r["layout"], r["seat"]][r["cue"]] = int(r["pct_left"]) / 100
    return out


def viewpoint_probs(predictions, source):
    """Translate screen-left probabilities to probabilities of adopting the speaker view."""
    words = ("left", "right", "front", "back")
    p = np.array([predictions[cue] for cue in words[: len(source)]])
    speaker = np.where(np.array(source) == "F1", p, 1 - p)
    return speaker.reshape(-1, 2).mean(axis=1)


def policy_weights(p):
    # Each axis has two complementary mappings of word to intended folder.
    p = np.atleast_2d(p)
    view = np.stack((p, 1 - p), axis=-1).reshape(len(p), -1)
    best = np.isclose(view, view.max(axis=1, keepdims=True))
    return (best / best.sum(axis=1, keepdims=True)).mean(axis=0)


def simulate_panel(rng, train, prior):
    picked = np.array([r["first_per_axis"] for r in train])
    samples = 3 * len(prior)
    rank = rng.random((5000, len(train)))
    donors = np.argsort(rank, axis=1)[:, :samples].reshape(-1, len(prior), 3)
    votes = picked[donors, np.arange(len(prior))[None, :, None]].mean(axis=2)
    return {
        "model": policy_weights(prior),
        "three_per_axis": policy_weights(votes),
        "model_plus_three": policy_weights((votes + prior) / 2),
        "population_first_per_axis": policy_weights(picked.mean(axis=0)),
    }


def evaluate():
    rng = np.random.default_rng(764)
    preds = forecasts()
    boards = defaultdict(list)
    for r in cases(SOURCE, require_prior=False):
        key = r["board"][:3]
        if len(r["scores"]) == len(preds[key]):
            boards[key].append(r)
    assert len(boards) == 10
    records = []
    scenes = {}
    for key, cases_at_table in sorted(boards.items()):
        per_scene = []
        prior = viewpoint_probs(preds[key], cases_at_table[0]["speaker_folders"])
        for schedule in sorted({r["schedule"] for r in cases_at_table}):
            train = [r for r in cases_at_table if r["schedule"] != schedule]
            weights = simulate_panel(rng, train, prior)
            for r in cases_at_table:
                if r["schedule"] == schedule:
                    scores = {k: float(r["scores"] @ v) for k, v in weights.items()}
                    scores["gain_over_model"] = (
                        scores["model_plus_three"] - scores["model"]
                    )
                    records.append((r, scores))
                    per_scene.append(scores["gain_over_model"])
        scenes[".".join(key)] = float(np.mean(per_scene))
    result = {"all": summarize(records), "by_scene_gain": scenes}
    for kind in ["shared_axis", "both_conflict", "lateral_only"]:
        result[kind] = summarize([(r, s) for r, s in records if r["kind"] == kind])
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
