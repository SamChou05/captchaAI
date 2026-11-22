"""Evaluate transfer from human camera labels to generated clips."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

TOKENS = [
    "forward",
    "backward",
    "left",
    "right",
    "camera_l",
    "camera_r",
    "camera_up",
    "camera_down",
]


def external_test(group):
    stamp = hashlib.sha256(("camerabench-transfer-v1:" + group).encode()).digest()
    return int.from_bytes(stamp[:4], "big") % 4 == 0


def fit_predict(x, y, query, seed):
    clf = ExtraTreesClassifier(
        n_estimators=80,
        max_depth=14,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=seed,
    )
    clf.fit(x, y)
    p = np.zeros((len(query), len(TOKENS)), np.float32)
    p[:, clf.classes_] = clf.predict_proba(query)
    return p


def unique_draw(rng, available, groups, n):
    ids = []
    used = set()
    for i in rng.permutation(available):
        if groups[i] not in used:
            used.add(groups[i])
            ids.append(i)
            if len(ids) == n:
                return np.array(ids)
    raise ValueError("Not enough source groups")


def match(rng, examples, possible, groups, labels):
    ids = []
    used = set()
    for k in examples:
        for j in rng.permutation(possible[labels[possible] == k]):
            if groups[j] not in used:
                ids.append(j)
                used.add(groups[j])
                break
        else:
            raise ValueError("No matched group available")
    return np.array(ids)


def rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def bucket(group):
    stamp = hashlib.sha256(("joystick-split-v1:" + group).encode()).digest()
    return int.from_bytes(stamp[:4], "big") % 20


def prepare(root):
    external = sorted(rows(root / "external/external.jsonl"), key=lambda r: r["path"])
    external_x = np.array([r["features"] for r in external], np.float32).mean(1)
    external_y = np.array([TOKENS.index(r["label"]) for r in external])
    external_groups = np.array([r["group"] for r in external])
    held_out = np.array([external_test(s) for s in external_groups])
    world = root / "worldreward"
    manifest = rows(world / "manifest.jsonl")
    keys = np.array([m["pair_id"] for m in manifest])
    by_key = {m["pair_id"]: m["group_id"] for m in rows(world / "scene_groups.jsonl")}
    slots = {
        (m["pair_id"], m["side"]): m["features"]
        for m in rows(root / "flow/slots.jsonl")
    }
    groups = np.array([by_key[k] for k in keys])
    split = np.array([bucket(group) for group in groups])
    tokens = np.array([m["actions"] for m in manifest])
    keep = np.isin(tokens[:, 0], TOKENS) & (tokens[:, :1] == tokens[:, :4]).all(1)
    train = keep & (split < 10)
    test = keep & (split >= 13)
    raw = np.asarray(
        [[slots[k, side] for side in ("left", "right")] for k in keys], np.float32
    )
    world_x = raw[train, :, :4].mean(2).reshape(-1, 46)
    world_groups = np.repeat(groups[train], 2)
    world_y = np.repeat([TOKENS.index(t) for t in tokens[train, 0]], 2)
    x = np.vstack([external_x[~held_out], world_x])
    y = np.hstack([external_y[~held_out], world_y])
    source_groups = np.hstack([external_groups[~held_out], world_groups])
    is_external = np.arange(len(x)) < sum(~held_out)
    windows = []
    targets = []
    indices = []
    first = []
    for i, index in enumerate(np.flatnonzero(test)):
        start = 0
        for t, slots in itertools.groupby(tokens[index]):
            n = len(list(slots))
            if t in TOKENS and n >= 4:
                windows.extend(raw[index, :, start : start + 4].mean(1))
                targets.extend([TOKENS.index(t)] * 2)
                indices.extend([i * 2, i * 2 + 1])
                first.extend([start == 0] * 2)
            start += n
    query = np.vstack([external_x[held_out], windows])
    meta = {
        "e_groups": external_groups[held_out],
        "e_classes": external_y[held_out],
        "w_groups": groups[test],
        "w_ids": keys[test],
        "w_classes": np.array(targets),
        "w_index": np.array(indices),
        "prefix": np.array(first),
    }
    assert not set(source_groups) & set(external_groups[held_out]) and not set(
        source_groups
    ) & set(meta["w_groups"])
    return x, y, source_groups, is_external, query, meta


def run(root):
    rng = np.random.default_rng(17021)
    x, y, source_groups, is_ext, query, meta = prepare(root)
    external_train = np.flatnonzero(is_ext)
    world_train = np.flatnonzero(~is_ext)
    scores = {}
    labels = meta["w_classes"]
    indices = meta["w_index"]
    prefix = meta["prefix"]
    external_count = len(meta["e_classes"])
    for rep in range(50):
        external = unique_draw(rng, external_train, source_groups, 64)
        commands = match(rng, y[external], world_train, source_groups, y)
        base = unique_draw(
            rng,
            world_train[~np.isin(source_groups[world_train], source_groups[commands])],
            source_groups,
            64,
        )
        assert np.array_equal(y[commands], y[external])
        seed = 8000 + rep
        teacher = fit_predict(
            x[world_train], y[world_train], np.vstack([query, x[external]]), seed
        )
        estimates = teacher[len(query) :]
        uncertain = np.argsort(estimates.max(axis=-1), kind="stable")[:16]
        pseudo = y.copy()
        pseudo[external] = estimates.argmax(-1)
        meta.setdefault("teacher_uncertain_accuracy", []).append(
            (pseudo[external[uncertain]] == y[external[uncertain]]).mean()
        )
        meta.setdefault("teacher_pool_accuracy", []).append(
            (pseudo[external] == y[external]).mean()
        )
        arms = {
            "E16": external[:16],
            "W16": commands[:16],
            "E64": external,
            "W64": commands,
            "W64+E64": np.r_[base, external],
            "W64+W64": np.r_[base, commands],
            "Wall": world_train,
            "Wall+E64": np.r_[world_train, external],
            "Wall+P64": np.r_[world_train, external],
            "Wall+E16": np.r_[world_train, external[:16]],
            "Wall+uncertainE16": np.r_[world_train, external[uncertain]],
            "Wall+uncertainP16": np.r_[world_train, external[uncertain]],
        }
        for name, ids in arms.items():
            target = (
                pseudo[ids] if name in ("Wall+P64", "Wall+uncertainP16") else y[ids]
            )
            p = (
                teacher[: len(query)]
                if name == "Wall"
                else fit_predict(x[ids], target, query, seed)
            )
            pred = p[external_count:]
            hits = pred[np.arange(len(labels)), labels]
            full = np.bincount(indices, weights=hits) / np.bincount(indices)
            result = {
                "ext": p[:external_count].argmax(-1),
                "rec": pred[prefix].argmax(-1),
                "prefix": hits[prefix],
                "full": full,
            }
            for key, value in result.items():
                scores.setdefault(name + "_" + key, []).append(value)
        if rep % 10 == 0:
            print(rep, flush=True)
    meta.update(scores)
    return {key: np.asarray(value) for key, value in meta.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    np.savez_compressed(root / "external/scores.npz", **run(root))
