"""Label-free motion rules and a requested-command decoder as cross-scene comparators."""

import json

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from panel import bootstrap
from prior import FOLDS, ROOT, data


def main():
    d = data()
    clips = json.loads((ROOT / "clips.json").read_text())
    flow = {r["id"]: r["x"] for r in map(json.loads, (ROOT / "flow.jsonl").open())}
    features = np.array([flow[c["id"]] for c in clips])
    actions = np.array([c["action"] for c in clips])
    pos = {c["id"]: i for i, c in enumerate(clips)}
    # The field-cosine features depend on requested command. Exclude them
    # and recover the unsigned-by-command polynomial coefficients.
    s = np.where(np.isin(actions, ["left", "turn_left", "forward", "tilt_up"]), 1, -1)
    motion = features.copy()
    motion[:, 9:21] *= s[:, None]
    idx = [0, 1, *range(7, 21)]
    motion = motion[:, idx + [i + 21 for i in idx]]
    scene_fold = dict(zip(d["group"], d["folds"]))
    fold = np.array([scene_fold[c["scene"]] for c in clips])
    fitted = np.zeros(len(motion))
    correct = np.zeros(len(motion))
    for i in range(FOLDS):
        tr = fold != i
        model = ExtraTreesClassifier(
            n_estimators=128, min_samples_leaf=4, random_state=193
        )
        model.fit(motion[tr], actions[tr])
        post = model.predict_proba(motion[~tr])
        fitted[~tr] = (post * (model.classes_[None, :] == actions[~tr, None])).sum(1)
        correct[~tr] = model.classes_[post.argmax(1)] == actions[~tr]
    rules = {
        "speed": features[:, 0],
        "cosine": features[:, 2],
        "alignment": features[:, 4],
        "negative_relative_residual": -features[:, 6],
        "requested_probability": fitted,
    }
    p1, p2 = [np.array([pos[row[f"id{i}"]] for row in d["raw"]]) for i in (1, 2)]
    agree = {k: 0.5 + np.sign(v[p1] - v[p2]) * (d["y"] - 0.5) for k, v in rules.items()}
    boot = bootstrap(d["group"])
    mask = np.ones(len(p1), bool)
    result = {
        "no_human": {m: float(a.mean()) for m, a in agree.items()},
        "command_decoder_accuracy": float(correct.mean()),
    }
    best = max(agree, key=lambda k: agree[k].mean())
    result["best_rule_in_hindsight"] = best
    for budget in [64, 256, "all"]:
        h = np.load(ROOT / f"route_{budget}.npz")["agree"][-1]
        result["gain_vs_best_" + str(budget)] = boot(h - agree[best], mask)
    print(result)
    (ROOT / "automatic.json").write_text(json.dumps(result, indent=2))
    np.savez(ROOT / "automatic.npz", **agree)


if __name__ == "__main__":
    main()
