"""Collect the archived GeckoNum counts and the independent model predictions.

Run from the case preparation directory after all three prediction streams
and the blind packets have finished. No benchmark images enter the replay.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def records(file):
    with Path(file).open() as f:
        return [json.loads(line) for line in f]


def stream(name, field, keys, missing=None):
    indexed = {v["id"]: v[field] for v in records(name + ".jsonl")}
    return np.array([indexed[k] if indexed[k] is not None else missing for k in keys])


def save():
    labels = sorted(records("labels.jsonl"), key=lambda s: (s["split"], s["image_id"]))
    keys = [r["id"] for r in labels]
    assert len(labels) == len(set(keys)) == 1276
    images = {
        hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest() for r in labels
    }
    assert len(images) == len(labels)
    blind_map = json.loads(Path("blind_map.json").read_text())
    codex = {}
    matched = set()
    for folder in "abcde":
        with (Path("blind") / folder / "answers.csv").open() as f:
            for code, count in csv.reader(f):
                assert blind_map[code] not in codex
                codex[blind_map[code]] = int(count)
                if folder == "c":
                    matched.add(blind_map[code])
    assert len(codex) == 1276 and len(matched) == 128
    # Reader saw an unrelated numeric source ID and answer before receiving
    # shuffled sheets. Drop this training case from every joined experiment.
    labels = [r for r in labels if r["id"] != "000912c0f09fe9f5"]
    keys = [r["id"] for r in labels]
    fields = (
        "id",
        "model",
        "split",
        "dataset_id",
        "image_id",
        "question_id",
        "question",
        "entity",
        "raw_answers",
        "noun",
        "prompt_type",
        "target",
        "answers",
        "annot_ids",
    )
    data = {field: np.array([r[field] for r in labels]) for field in fields}
    data.update(
        qwen=stream("qwen", "probs", keys),
        qwen_presence=stream("qwen_presence", "probs", keys),
        grounding=stream("grounding", "box_scores", keys),
        grounding_strict=stream("grounding", "all_token_scores", keys),
        molmo=stream("molmopoint_direct", "count", keys, missing=-1),
        molmo_points=stream("molmopoint", "count", keys, missing=-1),
        matched=np.array([k in matched for k in keys]),
        codex=np.array([codex.get(k, -1) for k in keys]),
    )
    np.savez_compressed(Path(__file__).with_name("cases.npz"), **data)


if __name__ == "__main__":
    save()
