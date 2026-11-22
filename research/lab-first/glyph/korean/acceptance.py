"""Ship or hold a candidate, distinguishing validity feedback from target fidelity."""

import json

import numpy as np

from analysis import diff, save, weights
from choose import fixed
from data import ROOT, records


def calibrated(x, y, target):
    out = np.zeros(len(y))
    for s in set(target):
        train = target != s
        levels = np.unique(x[train])
        cuts = np.r_[-1, (levels[:-1] + levels[1:]) / 2, 4]
        acc = ((x[train, None] >= cuts) == y[train, None]).mean(0)
        cutoff = cuts[np.argmax(acc)]
        out[~train] = x[~train] >= cutoff
    return out.astype(bool)


def main():
    rows = records()
    all_pred = json.loads((ROOT / "predictions.json").read_text())
    fresh = np.array([r["group"] == "unaudited" for r in rows])
    items = [r for r in rows if r["group"] == "unaudited"]
    score = np.array(fixed(items)["mean_terms"])
    target = np.array([r["target"] for r in items])
    sets = sorted(set(target))
    choose = {}
    choose["items"] = [np.array([i]) for i in range(len(items))]
    choose["all_targets"] = []
    choose["multiple"] = []
    for s in sets:
        j = np.where(target == s)[0]
        top = j[np.isclose(score[j], score[j].max())]
        choose["all_targets"].append(top)
        if len(j) > 1:
            choose["multiple"].append(top)
    bit = np.array([r["a_valid"] for r in items])
    report = {}
    for task in ["valid", "match"]:
        source = np.array([r["a_" + task] for r in items])
        truth = np.array([r["b_" + task] for r in items])
        options = {
            "always_ship": np.ones(len(items), bool),
            "human_typeable": bit,
            "human_task": source,
            "calibrated_jamo": calibrated(score, source, target),
        }
        for k in ["full", "trees", "fresh_trees", "paddle"]:
            options[k] = np.array(all_pred[task][k])[fresh] >= 0.5
        options["jamo_one"] = score >= 1
        if task == "match":
            for k in ["paddle", "fresh_trees"]:
                options[k + "_validity"] = np.array(all_pred["valid"][k])[fresh] >= 0.5
        cohort = {}
        for name, sets in choose.items():
            w = weights([target[j[0]] for j in sets])
            values = {}
            out = {}
            for k, p in options.items():
                v = [np.mean(p[j] == truth[j]) for j in sets]
                values[k] = np.array(v)
                out[k] = {
                    "hits": float(sum(v)),
                    "false_ship": float(sum(np.mean(p[j] & ~truth[j]) for j in sets)),
                    "false_hold": float(sum(np.mean(~p[j] & truth[j]) for j in sets)),
                }
            effects = {
                k: diff(w, values["human_typeable"] - values[k])
                for k in ["calibrated_jamo", "trees", "fresh_trees", "paddle"]
            }
            cohort[name] = {
                "groups": len(sets),
                "valid_ships": float(sum(np.mean(truth[j]) for j in sets)),
                "results": out,
                "human_typeable_minus": effects,
            }
        report[task] = cohort
    save("acceptance.json", report)
    for k, v in report["match"].items():
        print(k, v["valid_ships"], {n: d["hits"] for n, d in v["results"].items()})


if __name__ == "__main__":
    main()
