"""Collect model forecasts and matched worker responses on the fixed spatial sample."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit


def indexed(path):
    with Path(path).open() as f:
        return {r["id"]: r for r in map(json.loads, f)}


def read_blind(name):
    mapping = json.loads(Path("blind_map.json").read_text())
    with Path("blind", name, "answers.csv").open() as f:
        rows = {mapping[r[0]]: list(map(int, r[1:])) for r in csv.reader(f)}
    assert len(rows) == 256
    return rows


def boxes(record, grounding):
    key = record["id"]
    obj = grounding[key + "_noun"]
    anchor = grounding[key + "_anchor"]
    side = record["side"]
    dim = 0 if side in {"left", "right"} else 1
    sign = 1 if side in {"right", "below"} else -1
    count = record["total"]
    dist = (np.array(obj["points"])[:count, dim] - anchor["points"][0][dim]) * sign
    prob = np.ones(1)
    for x in expit(dist * 12):
        prob = np.convolve(prob, [1 - x, x])
    return {
        "gd_count": int(np.sum(np.array(obj["scores"]) > 0.35)),
        "gd_scores": obj["scores"][:4] + anchor["scores"][:2],
        "gd_geom": int(np.sum(dist > 0)),
        "gd_geom_soft": np.pad(prob, (0, 4 - len(prob))),
        "gd_min_dist": float(np.min(np.abs(dist))) if len(dist) else 0.0,
    }


def pointed(r, by_id):
    key = r["id"]
    target, anchor, spatial = (by_id[key + "_" + str(i)] for i in range(3))

    def count(x):
        return x["direct"] if x["direct"] is not None else len(x["positions"])

    p = np.array(target["positions"]).reshape(-1, 2)
    q = np.array(anchor["positions"]).reshape(-1, 2)
    side = r["side"]
    dim = 0 if side in {"left", "right"} else 1
    sign = 1 if side in {"right", "below"} else -1
    ok = len(p) > 0 and len(q) > 0
    diff = sign * (p[:, dim] - np.median(q[:, dim])) if ok else np.array([])
    k = r["total"]
    seen = (diff > 0).sum()
    guess = int(seen) if ok else count(spatial)
    # Scale the observed fraction of points by the known count if model counts differ.
    adjusted = round(k * seen / len(p)) if ok else guess
    # Preserve geometric evidence for ambiguous cases near the landmark.
    if ok:
        distribution = np.ones(1)
        for z in expit(diff * 12):
            distribution = np.convolve(distribution, [1 - z, z])
        soft = np.zeros(4)
        for j, weight in enumerate(distribution):
            soft[min(j, k)] += weight
    else:
        soft = np.eye(4)[min(guess, k)]
    return {
        "molmo_total": count(target),
        "molmo_anchor": count(anchor),
        "molmo_points_total": len(p),
        "molmo_points_anchor": len(q),
        "molmo_direct": count(spatial),
        "molmo_relation_points": len(spatial["positions"]),
        "molmo_geom": guess,
        "molmo_scaled": adjusted,
        "molmo_soft": soft,
        "molmo_geometry_available": ok,
    }


def freeze():
    items = indexed("labels.jsonl")
    keys = sorted(items)
    base_columns = (
        "id",
        "dataset_id",
        "image_id",
        "model",
        "direction",
        "noun",
        "anchor",
        "side",
        "total",
        "answers",
        "workers",
        "questions",
    )
    cols = {k: np.array([items[id_][k] for id_ in keys]) for k in base_columns}
    direct = read_blind("direct")
    staged = read_blind("staged")
    cols["codex_direct"] = np.array([direct[k][0] for k in keys])
    cols["codex_staged"] = np.array([staged[k] for k in keys])
    lookup = json.loads(Path("known_map.json").read_text())
    with Path("blind/known/answers.csv").open() as f:
        known = {lookup[r[0]]: np.array(r[1:], float) / 100 for r in csv.reader(f)}
    assert len(known) == 159
    cols["codex_known"] = np.array(
        [known[k] if items[k]["total"] else [1, 0, 0, 0] for k in keys]
    )
    assert np.allclose(cols["codex_known"].sum(axis=1), 1)
    g = indexed("grounding.jsonl")
    cols["gd_points"] = np.array(
        [[g[k + "_" + role]["points"] for role in ("noun", "anchor")] for k in keys],
        dtype="float32",
    )
    features = [boxes(items[k], g) for k in keys]
    for feature in features[0]:
        cols[feature] = np.array([r[feature] for r in features])
    q = {}
    for r in map(json.loads, Path("qwen_passes.jsonl").read_text().splitlines()):
        q[r["pass"], r["id"]] = r["probs"]
    for name in ("direct", "total", "anchor", "known", "staged"):
        if all((name, k) in q for k in keys):
            cols[f"qwen_{name}"] = np.array([q[name, k] for k in keys])
    ways = indexed("qwen_threeway.jsonl")
    if len(ways) == 256:
        cols["qwen_threeway"] = np.array([ways[k]["probs"] for k in keys])
    molmo = indexed("molmo_decoded.jsonl")
    if len(molmo) == 3 * len(keys):
        count = max(len(v["positions"]) for v in molmo.values())
        positions = np.full((len(keys), 3, count, 2), np.nan, dtype="float32")
        for i, k in enumerate(keys):
            for qidx in range(3):
                pts = molmo[k + "_" + str(qidx)]["positions"]
                if pts:
                    positions[i, qidx, : len(pts)] = pts
        cols["molmo_positions"] = positions
        records = [pointed(items[k], molmo) for k in keys]
        for col in records[0]:
            cols[col] = np.array([r[col] for r in records])
    path = Path(__file__).with_name("cases.npz")
    np.savez_compressed(path, **cols)
    print("frozen", len(keys), [k for k in cols if k.startswith("qwen")])


if __name__ == "__main__":
    freeze()
