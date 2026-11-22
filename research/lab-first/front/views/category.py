"""Exploratory transfer: learn a camera preference for one furniture type from six other meshes."""

import json
import sys

import numpy as np

from analyze import (
    EXPERTS,
    EYE,
    compare,
    direct,
    fit,
    load,
    metric,
    read,
    summary,
    train_predict,
)


def normalized(signal, rows):
    centered = signal - signal.mean(axis=1, keepdims=True)
    return np.clip(centered / centered[rows].std(axis=(0, 1)), -4, 4)


def transfer_controls(train, rows, old, test, raw, experts, labels, meshes):
    # On old validation menus mimic the geometry model's performance on new types.
    signals = [raw[k].copy() for k in experts]
    base_x = normalized(np.stack(signals, axis=-1), old)
    _, same = direct(base_x, labels, old, test, meshes)
    category = np.array([r["category"] for r in rows])
    for cat in np.unique(category[old]):
        ix = old[category[old] == cat]
        training = [r for r in train if r["category"] != cat]
        signals[0][ix] = train_predict(training, [rows[k] for k in ix])
    x = normalized(np.stack(signals, axis=-1), old)
    w = fit(np.repeat(x[old], 2, axis=0), EYE[labels[old, :, 0].flatten()])
    return metric(x[test] @ w, labels[test]), same


def mature_control(data, experts):
    # Post hoc direct-vote sensitivity using the historical labels of all 19 types.
    rows, meshes, dev, test, _, raw, labels = data
    added = read("replication/train.jsonl")
    train = read("train.jsonl") + added
    known = {r["category"] for r in added}
    assert not {r["mesh"] for r in train} & set(meshes)
    test = np.array([i for i in test if rows[i]["category"] in known])
    assert len(test) == 811
    geometry = train_predict(train, rows)
    signals = [geometry] + [raw[k] for k in experts[1:]]
    x = normalized(np.stack(signals, axis=-1), dev)
    values, report = direct(x, labels, dev, test, meshes)
    report["training_menus"] = len(train)
    report["validation_menus"] = len(dev)
    geo = metric(geometry[test], labels[test])
    report["geometry_alone"] = summary(geo)
    report["one_best_vs_geometry"] = compare(values["one_best"], geo, meshes[test])
    return report


def measure(data, mode, experts):
    rows, meshes, dev, test, _, raw, labels = data
    train = read("train.jsonl")
    target = np.array([r["category"] for r in rows])
    familiar_types = {r["category"] for r in train}
    originals = np.isin(target, list(familiar_types))
    if mode == "replication":
        test = test[~originals[test]]
    geo = np.array([r["geometry"] for r in rows], float)
    direction = geo[:, :, -3:]
    # Geometry descriptors measurable during rendering and explicit camera direction.
    attrs = np.delete(geo[:, :, :8], 6, axis=2)
    view = np.dstack((attrs, direction, np.abs(direction)))
    votes = EYE[labels[:, :, 0]]
    baseline = np.zeros((len(test), 2))
    menus = {}
    baseline_choices = {
        key: np.zeros_like(baseline) for key in [*experts, "consensus", "prior_without_geometry"]
    }
    for cat in np.unique(target[test]):
        # Both comparisons hold target class out of score calibration.
        old = dev[originals[dev] & (target[dev] != cat)]
        new = dev[target[dev] == cat]
        ix = np.flatnonzero(target[test] == cat)
        heldout = test[ix]
        assert len(set(meshes[new])) == 6 and len(set(meshes[heldout])) == 17
        signals = {k: raw[k] for k in experts}
        if mode == "withheld":
            signals["geometry"] = train_predict([r for r in train if r["category"] != cat], rows)
        x = normalized(np.stack(list(signals.values()), axis=-1), old)
        w = fit(np.repeat(x[old], 2, axis=0), votes[old].reshape(-1, 3))
        prior = x @ w
        baseline[ix] = metric(prior[heldout], labels[heldout])
        for k in experts:
            baseline_choices[k][ix] = metric(signals[k][heldout], labels[heldout])
        consensus = (x[:, :, 0] + x[:, :, 1:4].mean(axis=2) + x[:, :, 4:].mean(axis=2)) / 3
        baseline_choices["consensus"][ix] = metric(consensus[heldout], labels[heldout])
        no_geo = x[:, :, 1:]
        ng = no_geo @ fit(np.repeat(no_geo[old], 2, axis=0), votes[old].reshape(-1, 3))
        baseline_choices["prior_without_geometry"][ix] = metric(ng[heldout], labels[heldout])
        calib = normalized(view, old)
        menus[cat] = (new, ix, calib, prior, consensus)
    if mode == "replication":
        old = dev[originals[dev]]
        shifted, same = transfer_controls(train, rows, old, test, raw, experts, labels, meshes)
        baseline_choices["shift_calibrated"] = shifted
    result = {
        "n": len(test),
        "meshes": len(set(meshes[test])),
        "prior": summary(baseline),
        "controls": {k: summary(v) for k, v in baseline_choices.items()},
    }
    if mode == "replication":
        result["same_menu"] = same
    for budget in (8, 24):
        effects = {
            k: np.zeros_like(baseline)
            for k in (
                "human",
                "prior_labels",
                "vlm_labels",
                "human_without_pose",
                "human_ranking",
                "prior_ranking",
                "consensus_labels",
                "cnn_labels",
            )
        }
        for seed in range(20):
            rng = np.random.default_rng(seed)
            for cat, (new, ix, features, prior, consensus) in menus.items():
                picks = rng.choice(new, min(budget, len(new)), replace=False)
                rank = labels[picks, rng.integers(2, size=len(picks))]
                human = EYE[rank[:, 0]]
                prior_order = np.argsort(-prior[picks], axis=1, kind="stable")
                extra = {"human_ranking": rank, "prior_ranking": prior_order}
                teachers = {
                    "human": human,
                    "human_ranking": human,
                    "prior_ranking": EYE[prior_order[:, 0]],
                    "prior_labels": EYE[prior[picks].argmax(axis=1)],
                    "vlm_labels": EYE[raw["vlm"][picks].argmax(axis=1)],
                    "human_without_pose": human,
                    "consensus_labels": EYE[consensus[picks].argmax(axis=1)],
                    "cnn_labels": EYE[raw["unfiltered"][picks].argmax(axis=1)],
                }
                test_ix = test[ix]
                for key, y in teachers.items():
                    # Leave out axis and "above" features for the view-only sensitivity.
                    values = (
                        features[:, :, [0, 1, 3, 4, 5, 6]]
                        if key == "human_without_pose"
                        else features
                    )
                    w = fit(
                        values[picks], y, ranking=extra.get(key), offset=prior[picks], penalty=4
                    )
                    score = prior[test_ix] + values[test_ix] @ w
                    effects[key][ix] += metric(score, labels[test_ix]) / 20
        entry = {
            k: {**summary(v), **compare(v, baseline, meshes[test])} for k, v in effects.items()
        }
        entry["human_vs_prior_labels"] = compare(
            effects["human"], effects["prior_labels"], meshes[test]
        )
        entry["ranking_vs_one"] = compare(effects["human_ranking"], effects["human"], meshes[test])
        if budget == 24:
            entry["cluster_by_category"] = compare(effects["human"], baseline, target[test])
            entry["human_vs_consensus_labels"] = compare(
                effects["human"], effects["consensus_labels"], meshes[test]
            )
            entry["human_vs_frozen"] = {
                k: compare(effects["human"], v, meshes[test]) for k, v in baseline_choices.items()
            }
            by_category = {}
            for cat, (new, ix, *_) in menus.items():
                name = meshes[new[0]].rsplit("_", 1)[0]
                by_category[name] = {
                    "votes": min(budget, len(new)),
                    "testing": len(ix),
                    "prior": summary(baseline[ix]),
                    **{k: summary(effects[k][ix]) for k in ("human", "prior_labels")},
                }
            entry["categories"] = by_category
        result[budget] = entry
    return result


def main():
    replication = "--replication" in sys.argv
    known = "--known" in sys.argv
    data = load(replication=replication, include_known=known)
    experts = [*EXPERTS, "known"] if known else EXPERTS
    modes = ["replication"] if replication else ["withheld", "familiar"]
    result = {mode: measure(data, mode, experts) for mode in modes}
    if replication:
        result["replication"]["mature_control"] = mature_control(data, experts)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
