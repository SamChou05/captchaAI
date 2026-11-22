"""Recompute paired comparisons from the compact, de-identified ClickMe study."""

import json
from pathlib import Path

import numpy as np


class Panel:
    """Resample fine-grained ImageNet categories, retaining all images in each category."""

    def __init__(self, labels):
        _, self.group = np.unique(labels, return_inverse=True)
        n = self.group.max() + 1
        self.weights = (
            np.random.default_rng(459)
            .multinomial(n, np.ones(n) / n, size=3000)
            .astype(float)
        )
        self.denominator = self.weights @ np.bincount(self.group)

    def report(self, values, names, controls):
        values = values.astype(float)
        idx = {name: i for i, name in enumerate(names)}
        means = values.mean(axis=0)
        totals = np.stack([np.bincount(self.group, weights=c) for c in values.T], 1)
        dist = (self.weights @ totals) / self.denominator[:, None]
        changes = {}
        for arm, other in controls:
            old, new = idx[other], idx[arm]
            delta = dist[:, new] - dist[:, old]
            changes[arm + "_minus_" + other] = [
                means[new] - means[old],
                *np.quantile(delta, [0.025, 0.975]),
            ]
        return {"values": dict(zip(names, means)), "differences": changes}


def run(path):
    arr = np.load(path)
    y = arr["label"]
    groups = Panel(y)
    multi = arr["multi"]
    with_people = Panel(y[multi])
    res = {"inventory": json.loads(str(arr["inventory"]))}
    arms = [
        ("point", "center"),
        ("point", "trace"),
        ("short", "trace"),
        ("point", "search_peak"),
        ("trace", "search_peak"),
        ("point", "cam_peak"),
    ]
    for rec in ["deit", "efficientnet_v2_s"]:
        names = list(arr["location_names"])
        if rec == "efficientnet_v2_s":
            # The ensemble contains EfficientNet and is a valid held-out control only for DeiT.
            assert names[-1] == "ensemble"
            names = names[:-1]
        res["crop_" + rec] = groups.report(
            arr["crop_" + rec][:, : len(names)], names, arms
        )
    res["mobile"] = Panel(y[arr["mobile"]]).report(
        arr["crop_deit"][arr["mobile"]], arr["location_names"], arms
    )
    res["mobile_count"] = int(arr["mobile"].sum())
    res["literal_one_point"] = int((arr["lengths"][:, 0] == 1).sum())
    comparisons = [
        ("point", "auto"),
        ("short", "auto"),
        ("trace", "auto"),
        ("point", "trace"),
        ("point", "shuffle"),
        ("trace", "shuffle"),
    ]
    for key in ("recipient", "coverage"):
        a = arr["aug_" + key + "_deit"]
        panel = groups if key == "recipient" else with_people
        vals = a if key == "recipient" else a[multi]
        res["augment_" + key] = {
            "classification": panel.report(vals, arr["aug_names"], comparisons),
            "human_coverage": with_people.report(
                arr["aug_" + key + "_human"], arr["aug_names"], comparisons
            ),
        }
    compare = [
        ("point", "ce"),
        ("short", "ce"),
        ("trace", "ce"),
        ("point", "trace"),
        ("short", "trace"),
        ("point", "cam_peak"),
        ("trace", "cam_peak"),
        ("trace", "cam"),
        ("point", "shuffle"),
        ("trace", "shuffle"),
        ("point", "search"),
        ("trace", "search"),
        ("short", "cam_peak"),
    ]
    s = {}
    for name in ["outcome", "blur", "noise", "alignment", "map_ce"]:
        s[name] = groups.report(arr["student_" + name], arr["student_names"], compare)
    res["student"] = s
    res["brush_area"] = dict(zip(arr["brush_names"], arr["brush_cover"]))
    used = [
        ("brush_point", "brush_trace"),
        ("brush_short", "brush_trace"),
        ("area_short", "area_point"),
        ("area_trace", "area_short"),
        ("area_short", "area_search"),
        ("area_point", "area_search"),
    ]
    for j, model in enumerate(["efficientnet_v2_s", "deit"]):
        res["brush_" + model] = groups.report(
            arr["brush_correct"][:, j], arr["brush_names"], used
        )
    fine = arr["binary_truth"]
    p = arr["binary_probability"].astype(float)
    truth = fine < 398
    prob = np.where(truth, p, 1 - p)
    b = Panel(fine)
    names = arr["binary_names"]
    success = (prob > 0.5).astype(float)
    binary = {
        "seeds": len(p),
        "train_count": int(arr["binary_train_count"]),
        "test_count": len(fine),
        "test_classes": len(np.unique(fine)),
        "training_classes": int(arr["binary_train_classes"]),
        "test_animals": int(truth.sum()),
        "per_seed": dict(zip(names, success.mean(axis=2).T.tolist())),
        "top1": b.report(success.mean(0).T, names, compare),
        "nll": b.report(-np.log(np.maximum(prob, 1e-12)).mean(0).T, names, compare),
    }
    res["binary"] = binary
    for target in ("point", "trace"):
        x = arr["human_" + target]
        res["human_" + target] = {
            k: with_people.report(x[:, :, i], arr["human_names"], comparisons)
            for i, k in enumerate(("logloss", "hit3"))
        }
    controls = [
        ("point", "trace"),
        ("short", "trace"),
        ("random_point", "trace"),
        ("centroid", "trace"),
        ("trace", "shuffled_trace"),
        ("short", "shuffled_trace"),
    ]
    res["prefix_loss"] = groups.report(arr["prefix_ce"], arr["prefix_names"], controls)
    if "add_probe" in arr:
        names = ["base", *arr["continuous_names"]]
        control = [
            ("point", "base"),
            ("short", "base"),
            ("trace", "base"),
            ("point", "shuffle"),
            ("point", "random"),
        ]
        for name in ["continuous", "add_probe"]:
            res[name] = groups.report(
                np.column_stack([arr["crop_deit"][:, -1], arr[name]]), names, control
            )
        res["probe_used"] = dict(
            zip(arr["continuous_names"], arr["used_probe"].mean(0))
        )
    return res


if __name__ == "__main__":
    print(
        json.dumps(
            run(Path(__file__).with_name("measurements.npz")), indent=2, allow_nan=False
        )
    )
