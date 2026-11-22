"""Compare human and simulator demonstrations of successful corrections on new rooms."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import ALIASES, ROOT, STEPS


def center(body):
    if body["type"] == "Ball":
        return np.array(body["position"], dtype=float)
    if body["type"] == "Compound":
        vertices = np.vstack(body["polys"])
    else:
        vertices = np.array(body.get("vertices", body.get("points")))
    vertices = vertices.astype(float)
    return (vertices.min(axis=0) + vertices.max(axis=0)) / 2


def features(scene, row, legal):
    """Geometry known before a correction, with legality but no simulated outcomes."""
    objects = scene["world"]["objects"]
    goal = scene["world"]["gcond"]
    names = goal.get("objlist") or [goal["obj"]]
    targets = [center(objects[k]) for k in names]
    destination = [center(objects[goal["goal"]])]
    movable = [center(o) for o in objects.values() if float(o.get("density", 0)) > 0]
    offsets = np.array(STEPS).reshape(8, 4, 2)
    positions = offsets + [float(row["x"]), float(row["y"])]
    columns = [offsets[:, 0, :] / 15, legal.astype(float)]
    for points in [targets, destination, movable]:
        delta = (positions[:, :, None, :] - np.array(points)) / 600
        distances = np.linalg.norm(delta, axis=-1)
        # The tool drops, so being horizontally aligned above an object is useful.
        above = np.abs(delta[..., 0]) + np.maximum(-delta[..., 1], 0)
        for distance in [distances, above]:
            value = np.where(legal, distance.min(axis=-1), 2.0).min(axis=-1)
            columns.append(value[:, None])
    return np.column_stack(columns)


def load(source):
    with (ROOT / "placements.csv").open() as f:
        rows = list(csv.DictReader(f))
    grids = np.array([list(r["grid"]) for r in rows]).reshape(-1, 8, 4)
    scenes = {}
    inputs = []
    for row, g in zip(rows, grids):
        name = row["room"]
        if name not in scenes:
            file = (
                source
                / "environment"
                / "Trials"
                / row["stage"]
                / (ALIASES.get(name, name) + ".json")
            )
            scenes[name] = json.loads(file.read_text())
        inputs.append(features(scenes[name], row, g != "-"))
    train = np.array([r["stage"] == "Original" for r in rows])
    human = np.eye(8)[[int(r["direction"]) for r in rows]]
    rooms = np.array([r["room"] for r in rows])
    assert set(rooms[train]).isdisjoint(rooms[~train])
    return np.array(inputs), grids, human, rooms, train


def policy(x, train, test, choice):
    """Ridge ranker fitted on within-episode centered direction features."""
    centered = x - x.mean(axis=1, keepdims=True)
    scale = centered[train].std(axis=(0, 1))
    scale[scale < 1e-10] = 1
    features = centered / scale
    a = features[train].reshape(-1, x.shape[-1])
    z = choice[train].ravel()
    w = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ z)
    return features[test] @ w


def evaluate(source):
    x, grids, human, rooms, original = load(source)
    available = (grids != "-").sum(axis=2)
    hits = (grids == "1").sum(axis=2)
    win = hits > 0
    train = original & (human * win).any(axis=1)
    test = ~original
    assert train.sum() == 79 and test.sum() == 149
    out = {}

    def success(scores):
        scores = np.where(available[test] > 0, scores, -np.inf)
        best = scores == scores.max(axis=1, keepdims=True)
        return (best * win[test]).sum(axis=1) / best.sum(axis=1)

    out["most_legal"] = success(available[test])
    out["human_79"] = success(policy(x, train, test, human))
    # Train with one equally successful direction per source state, chosen at random.
    rng = np.random.default_rng(812)
    checks = []
    for _ in range(100):
        random = np.where(win, rng.random(win.shape), -np.inf)
        direction = np.eye(8)[random.argmax(axis=1)]
        checks.append(success(policy(x, train, test, direction)))
    out["synthetic_79"] = np.mean(checks, axis=0)
    out["synthetic_full"] = success(policy(x, original, test, win))
    out["human_minus_synthetic"] = out["human_79"] - out["synthetic_79"]
    ids = np.unique(rooms[test])
    sizes = np.array([(rooms[test] == room).sum() for room in ids])
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    result = {}
    for label, scores in out.items():
        sums = np.array([scores[rooms[test] == room].sum() for room in ids])
        stats = {"episode_mean": scores.mean(), "room_mean": (sums / sizes).mean()}
        if label == "human_minus_synthetic":
            boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            stats["episode_mean_95pct"] = np.quantile(boot, [0.025, 0.975]).tolist()
        result[label] = stats
    result["train_multiple_successful_directions"] = int(
        (win[train].sum(axis=1) > 1).sum()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned tool-games checkout")
    print(json.dumps(evaluate(parser.parse_args().source), indent=2))
