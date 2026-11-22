"""Learn which command was requested from motion in eight-frame video slots."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

SIDES = ("left", "right")


def rows(path):
    with path.open() as f:
        return [json.loads(s) for s in f]


def assign(group):
    stamp = hashlib.sha256(("joystick-split-v1:" + group).encode()).digest()
    bucket = int.from_bytes(stamp[:4], "big") % 20
    subset = "train" if bucket < 10 else "dev" if bucket < 13 else "test"
    return subset, stamp[4] % 3


def read(cache, flow):
    source = rows(cache / "manifest.jsonl")
    meta = {r["pair_id"]: r for r in rows(cache / "metadata.jsonl")}
    groupids = {r["pair_id"]: r["group_id"] for r in rows(cache / "scene_groups.jsonl")}
    data = {(r["pair_id"], r["side"]): r for r in rows(flow / "slots.jsonl")}
    assert len(data) == 2 * len(source) == 1520
    schema = json.loads((flow / "schema.json").read_text())
    ids = np.array([s["pair_id"] for s in source])
    groups = np.array([groupids[id] for id in ids])
    assert len(np.unique(groups)) == 533
    sets, folds = zip(*(assign(key) for key in groups))
    keys = lambda name: np.array(
        [[data[id, side][name] for side in SIDES] for id in ids], dtype=np.float32
    )
    features = keys("features")
    align = keys("alignment")
    assert features.shape == (760, 2, 23, 46) and align.shape == (760, 2, 23, 8)
    assert np.isfinite(features).all() and np.isfinite(align).all()
    names = np.array(schema["slot_features"] + schema["alignment_features"])
    models = np.array([[meta[i][side]["model"] for side in SIDES] for i in ids])
    commands = np.array([r["actions"] for r in source])
    categories, code = np.unique(commands, return_inverse=True)
    actions = np.repeat(code.reshape(len(ids), 1, 23), 2, axis=1)
    families = np.array([r["trajectory_group"] for r in source])
    styles = np.array([r["style"] for r in source])
    return {
        "ids": ids,
        "groups": groups,
        "split": np.array(sets),
        "fold": np.array(folds),
        "x": features,
        "align": align,
        "names": names,
        "models": models,
        "actions": actions,
        "tokens": categories,
        "families": families,
        "styles": styles,
    }


def predict(data, pose=None):
    x = data["x"]
    if pose is not None:
        with np.load(pose) as archive:
            index = {
                (key, side): i
                for i, (key, side) in enumerate(
                    zip(archive["pair_id"], archive["side"])
                )
            }
            values = archive["full"]
        extra = np.array(
            [[values[index[key, side]] for side in SIDES] for key in data["ids"]]
        )
        x = np.concatenate([x, extra], axis=-1)
    y = data["actions"]
    train = data["split"] == "train"
    probs = np.zeros((*y.shape, len(data["tokens"])), np.float32)
    for fold in [-1, 0, 1, 2]:
        valid = ~train if fold == -1 else train & (data["fold"] == fold)
        fit = train & ~valid
        assert not set(data["groups"][fit]) & set(data["groups"][valid])
        model = ExtraTreesClassifier(
            n_estimators=80,
            max_features=0.8,
            max_depth=14,
            min_samples_leaf=10,
            n_jobs=3,
            random_state=668,
        )
        model.fit(x[fit].reshape(-1, x.shape[-1]), y[fit].ravel())
        out = probs[valid]
        out[..., model.classes_] = model.predict_proba(
            x[valid].reshape(-1, x.shape[-1])
        ).reshape(*out.shape[:3], -1)
        probs[valid] = out
    assert np.allclose(probs.sum(-1), 1)
    return probs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("flow", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--pose", type=Path, help="Optional pose features for the inverse model"
    )
    p.add_argument(
        "--matched",
        action="store_true",
        help="Reserve the paired readers' matched scenes",
    )
    args = p.parse_args()
    data = read(args.source, args.flow)
    if args.matched:
        source = Path(__file__).resolve().parents[1] / "readers" / "responses.jsonl"
        blocks = {
            r["pair_id"]: r["block"] for r in rows(source) if r["cohort"] == "matched"
        }
        data["blocks"] = np.array([blocks.get(key, -1) for key in data["ids"]])
        test = data["blocks"] >= 0
        assert test.sum() == 54
        train = (data["split"] == "train") & ~np.isin(
            data["groups"], data["groups"][test]
        )
        data["split"] = np.where(train, "train", np.where(test, "test", "dev"))
    data["probs"] = predict(data, args.pose)
    np.savez_compressed(args.output, **data)
    print({k: int((data["split"] == k).sum()) for k in ("train", "dev", "test")})


if __name__ == "__main__":
    main()
