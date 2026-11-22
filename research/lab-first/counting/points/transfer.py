"""Train a last-point selector with existing anchors, generated completions or replayed clicks."""

import json

import numpy as np
from scipy.spatial.distance import cdist

from localization import automatic, interval, load, read
from replay import layout, single_point

BUDGET = 24
REPEATS = 100


def scene(row, context):
    # Candidates and features at train and test use only automatic outputs.
    boxes = row["boxes"][:12]
    dino = boxes[:, :2]
    molmo = row["molmo"]
    rad = row["rad"]
    size = np.array([row["width"], row["height"]])
    full = np.array(context["boxes"]).reshape(-1, 4)[:12, :2] * size
    given = row["known"]
    all_xy = np.concatenate([dino, molmo, given, full])
    nn = len(all_xy)

    def proximity(xy, weights):
        if not len(xy):
            return np.zeros(nn)
        return (np.exp(-0.5 * (cdist(all_xy, xy) / rad) ** 2) * weights).max(1)

    near = cdist(all_xy, dino).argmin(1)
    x = np.column_stack(
        [
            np.ones(nn),
            row["score"][near],
            1 / (1 + near),
            boxes[near, 2:] / size,
            proximity(dino, row["score"][: len(dino)]),
            proximity(full, np.asarray(context["score"][: len(full)])),
            proximity(molmo, 1.0),
            proximity(given, 1.0),
            np.full(nn, len(row["ref"]) / 6),
        ]
    )
    ref = row["ref"]
    hidden, shown = layout(row, 1)
    anchors = ref[shown]
    auto = automatic(row, anchors)["hybrid"]
    available = cdist(all_xy, anchors).min(1) > rad
    if not available.any():
        available[:] = True

    def soft(xy):
        return np.exp(-0.5 * (cdist(all_xy, xy).min(1) / rad) ** 2)

    anchor_scores = soft(anchors)

    def extended(point):
        return np.maximum(anchor_scores, soft([point]))

    teacher = extended(auto)
    people = []
    accepted = []
    for obs in row["observers"]:
        p = single_point(obs, ref, hidden, shown, rad)
        if p is not None:
            accepted.append(np.linalg.norm(ref[hidden[0]] - p) <= rad)
        people.append(extended(p) if p is not None else teacher)
    return dict(
        group=row["group"],
        accept=len(accepted) / len(people),
        usable=sum(accepted) / len(people),
        x=x,
        eligible=available,
        test_hit=cdist(all_xy, ref[hidden]).ravel() <= rad,
        anchor=anchor_scores,
        teacher=teacher,
        people=people,
        oracle=soft(ref),
    )


def main():
    context = read("dino_full")
    rows = [scene(r, context[r["id"]]) for r in load() if r["task"] == "penguin"]
    groups = np.array([r["group"] for r in rows])
    policies = ["anchor_only", "auto_complete", "human_complete", "full_reference"]
    rng = np.random.default_rng(37)
    result = np.zeros((len(rows), len(policies)))
    for heldout in sorted(set(groups)):
        test = np.flatnonzero(groups == heldout)
        for _ in range(REPEATS):
            train = rng.choice(np.flatnonzero(groups != heldout), BUDGET, replace=False)
            features = []
            outcomes = []
            for i in train:
                s = rows[i]
                features.append(s["x"])
                click = s["people"][rng.integers(len(s["people"]))]
                outcomes.append(np.column_stack([s["anchor"], s["teacher"], click, s["oracle"]]))
            x = np.concatenate(features)
            y = np.concatenate(outcomes)
            w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
            for i in test:
                t = rows[i]
                pred = t["x"] @ w
                pred[~t["eligible"]] = -np.inf
                result[i] += t["test_hit"][pred.argmax(0)]
    result /= REPEATS
    change = result[:, 2] - result[:, 1]
    acceptance = np.array([r["accept"] for r in rows])
    usable = np.array([r["usable"] for r in rows])
    update = {}
    for j, tag in enumerate(policies[:2]):
        gain = usable - acceptance * result[:, j]
        update[tag] = dict(
            corrected_pct=100 * (result[:, j] + gain).mean(),
            gain_pp=100 * gain.mean(),
            interval_pp=interval(gain, groups),
        )
    data = dict(
        new_tap_on_heldout=update,
        train_crops=BUDGET,
        draws=REPEATS,
        sites=len(set(groups)),
        test_crops=len(rows),
        candidate_ceiling_pct=100 * np.mean([r["test_hit"][r["eligible"]].any() for r in rows]),
        selected_location_hit_pct=dict(zip(policies, 100 * result.mean(0))),
        human_minus_auto_pp=100 * change.mean(),
        interval_pp=interval(change, groups),
    )
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
