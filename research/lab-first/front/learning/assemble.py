"""Assemble the quarter-turn view dataset. Preserve known relative rotations for lab use."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax


def read_json(path):
    return json.loads(path.read_text())


def align(packet, encoder, estimates, reader, template_reader):
    records = read_json(packet / "manifest.json")
    source = read_json(packet / "provenance.json")
    keys = read_json(packet / "key.json")
    idx = np.array([r["id"] for r in records])
    assert len(np.unique(idx)) == len(idx)
    with np.load(encoder) as file:
        assert np.array_equal(file["id"], idx)
        x = file["features"]
    props = [source[k] for k in idx]
    _, author = np.unique([v["asset"]["author"] for v in props], return_inverse=True)
    names = np.array([row["category"] for row in records])
    labels = np.array([keys[k] for k in idx])
    order = np.array([r["view_order"] for r in props])
    assert np.all(order[np.arange(len(order)), labels] == 1)
    # Store relative angles only. The original renderer's absolute zero could
    # reveal the reference. Set the *first shuffled view* to angle zero.
    order = (order - order[:, :1]) % 4
    result = {
        "id": idx,
        "author": author,
        "category": names,
        "order": order,
        "x": x,
        "curated": labels,
    }
    path = packet / "front_yaw_details.json"
    if path.exists():
        locations = read_json(path)
        result["yaw"] = np.array(
            [locations.get(k, {}).get("cano_nominal_yaw", np.nan) for k in idx]
        )
        result["up"] = np.array(
            [locations.get(k, {}).get("up_error", np.nan) for k in idx]
        )
        ca = np.array([locations.get(k, {}).get("answer_index", -1) for k in idx])
        result["cano"] = ca
    if reader:
        with reader.open() as file:
            votes = {k: int(v) for k, v in csv.reader(file)}
        assert set(idx).issubset(votes)
        result["codex"] = np.array([votes[k] for k in idx])
        if (packet / "template_key.json").exists():
            templates = read_json(packet / "template_provenance.json")
            truth = read_json(packet / "template_key.json")
            bias = {}
            for name, template in templates.items():
                angle = template["view_order"]
                bias[template["category"]] = angle[truth[name]] - angle[votes[name]]
            delta = np.array([bias[k] for k in names])
            ref = (order[np.arange(len(order)), result["codex"]] + delta) % 4
            result["offset"] = (order == ref[:, None]).argmax(1)
    if template_reader:
        with template_reader.open() as file:
            votes = {k: int(v) for k, v in csv.reader(file)}
        assert set(votes) == set(idx)
        result["template"] = np.array([votes[k] for k in idx])
    if estimates:
        rows = {r["id"]: r for r in map(json.loads, estimates.read_text().splitlines())}
        assert set(rows) == set(idx)
        for k, r in zip(idx, props):
            assert r["sha256"] == rows[k]["sha256"]
        predictions = [rows[k] for k in idx]
        p = np.array([r["quadrants"] for r in predictions])
        result.update(
            quad=p,
            orient=np.array([r["choice"] for r in predictions]),
            orient_constrained=np.array([r["constrained_choice"] for r in predictions]),
        )
        # A lab controls the cameras and can reason over all four rotations.
        # Hypothesis i implies the j-th view is (angle[j]-angle[i]) relative to the front.
        rel = (order[:, None, :] - order[:, :, None]) % 4
        score = (np.eye(4)[rel] * np.log(p[:, None, :, :] + 1e-12)).sum((2, 3))
        result["base"] = softmax(score, axis=1)
        result["joint"] = score.argmax(axis=1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--specialist", type=Path)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--template-reader", type=Path)
    args = parser.parse_args()
    data = align(
        args.packet, args.encoder, args.specialist, args.reader, args.template_reader
    )
    np.savez_compressed(args.out, **data)
