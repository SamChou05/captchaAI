"""Select one generated image per intended syllable against independent B ratings."""

import json

import numpy as np

from analysis import cohorts, diff, jamo, save, targets, weights
from data import ROOT, records


def candidates(scores):
    # Only the first and second choices matter. Resolve both kinds of tie uniformly.
    first = np.flatnonzero(np.isclose(scores, scores.max()))
    for i in first:
        rest = np.arange(len(scores)) != i
        second = np.flatnonzero(rest & np.isclose(scores, scores[rest].max()))
        for j in second:
            yield i, j, 1 / (len(first) * len(second))


def fixed(rows):
    fs = {}
    for r in rows:
        pred = [r[k + "_reading"] for k in ("clova", "easyocr", "paddleocr")]
        if "font" in r:
            pred.append(r["font"]["predicted_char"])
        agreement = [
            sum(u == v for u, v in zip(jamo(k), jamo(r["target"]), strict=True))
            for k in pred
        ]
        transforms = {
            "max_terms": max(agreement),
            "mean_terms": np.mean(agreement),
            "mean_confidence": 0.5
            * ((r["easyocr_confidence"] or 0) + (r["paddleocr_confidence"] or 0)),
        }
        for key, v in transforms.items():
            fs.setdefault(key, []).append(v)
    return fs


def run():
    rows = records()
    all_p = json.loads((ROOT / "predictions.json").read_text())
    for data in all_p.values():
        data.update(fixed(rows))
    a_valid = np.array([r["a_valid"] for r in rows])
    a_match = np.array([r["a_match"] for r in rows])
    ids = np.array([r["target"] for r in rows])
    out = {}
    for cohort, m in cohorts(rows).items():
        if cohort not in ("all300", "both87", "fresh44"):
            continue
        group = sorted(k for k in set(ids[m]) if (m & (ids == k)).sum() > 1)
        res = {}
        for task in ["valid", "match"]:
            y = (
                np.array([r["a_" + task] for r in rows], float)
                if cohort == "all300"
                else targets(rows, task)
            )
            scores = {}
            groups = {}
            for key in group:
                pick = np.where(m & (ids == key))[0]
                values = {"possible": y[pick].max(), "random": y[pick].mean()}
                for name in [
                    "majority",
                    "paddle",
                    "no_ocr",
                    "ocr",
                    "prior256",
                    "full",
                    "trees",
                    "fresh_trees",
                    "max_terms",
                    "mean_terms",
                    "mean_confidence",
                ]:
                    pred = np.array(all_p[task][name])[pick]
                    values[name] = y[pick[np.isclose(pred, pred.max())]].mean()
                if cohort != "all300":
                    for model in ("trees", "fresh_trees", "full"):
                        pred = np.array(all_p[task][model])[pick]
                        gates = {
                            "valid": a_valid,
                            "match": a_match,
                            "auto_valid": np.array(all_p["valid"]["trees"]) >= 0.5,
                        }
                        for name, gate in gates.items():
                            values[model + "_" + name] = sum(
                                w * y[pick[i if gate[pick[i]] else j]]
                                for i, j, w in candidates(pred)
                            )
                groups[key] = {
                    "n": len(pick),
                    "positives": int(y[pick].sum()),
                    "credit": values,
                }
                for k, v in values.items():
                    scores.setdefault(k, []).append(v)
            w = weights(group)
            effects = {}
            for a, b in [
                ("trees_valid", "trees"),
                ("trees_match", "trees"),
                ("trees_valid", "trees_auto_valid"),
                ("full_valid", "full"),
                ("fresh_trees_valid", "fresh_trees"),
                ("fresh_trees_match", "fresh_trees"),
                ("full", "ocr"),
                ("trees", "majority"),
            ]:
                if a in scores:
                    effects[a + " minus " + b] = diff(
                        w, np.array(scores[a]) - scores[b]
                    )
            res[task] = {
                "groups": len(group),
                "cases": sum(g["n"] for g in groups.values()),
                "mixed": sum(0 < g["positives"] < g["n"] for g in groups.values()),
                "hits": {k: float(sum(z)) for k, z in scores.items()},
                "difference": effects,
            }
        out[cohort] = res
    return out


if __name__ == "__main__":
    report = run()
    save("selection.json", report)
    print(report["fresh44"]["match"]["hits"])
