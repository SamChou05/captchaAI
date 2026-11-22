"""Held-out intended syllable, official human readings, and automated comparators."""

import json
import sys
from itertools import combinations

import numpy as np

from data import ROOT, records, valid


def jamo(s):
    if not valid(s):
        return (-1, -1, -1)
    n = ord(s) - 0xAC00
    return n // 588, (n % 588) // 28, n % 28


def common(s):
    if not valid(s):
        return False
    return len(s.encode("euc_kr")) == 2


def features(records, task):
    info = []
    for r in records:
        target = r["target"]
        f = r.get("font", {})
        fonts = [t[1] for t in f.get("per_font", [])]
        tm = f.get("predicted_char")
        readers = [r["clova_reading"], r["easyocr_reading"], r["paddleocr_reading"]]
        vals = [
            float(valid(v)) if task == "valid" else float(v == target) for v in readers
        ]
        ocr = [float(valid(v)) for v in readers] + [
            r["easyocr_confidence"] or 0.0,
            r["paddleocr_confidence"] or 0.0,
        ]
        ocr.extend(float(valid(a) and a == b) for a, b in combinations(readers, 2))
        geometry = [
            float(bool(f)),
            float(f.get("score", 0)),
            min(f.get("margin", 0) * 20, 1),
            float(f.get("font_agreement", 0)),
            min(5 * f.get("unexplained_ink", 0), 1),
            min(5 * f.get("missing_ink", 0), 1),
            float(common(tm)),
        ]
        generic = [1.0, float(r["area"]) * 3]
        a, v, c = jamo(target)
        target_info = [
            float(common(target)),
            float(a in (1, 4, 8, 10, 13)),
            float(v in (9, 10, 11, 14, 15, 16, 19)),
            float(c != 0),
            float(c in (3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 18)),
        ]
        if task == "match":
            generic += target_info
            for s in readers:
                ocr += [
                    float(x == y) for x, y in zip(jamo(s), jamo(target), strict=True)
                ] + [float(s == target)]
            geometry += [
                float(x == y) for x, y in zip(jamo(tm), jamo(target), strict=True)
            ] + [float(tm == target), fonts.count(target) / 3]
        cross = [float(valid(tm) and tm == v) for v in readers]
        geom = generic + geometry
        full = generic + ocr + geometry + cross
        info.append(
            {
                "no_ocr": geom,
                "raw": vals,
                "ocr": generic + ocr,
                "full": full,
                "informed": full + target_info if task == "valid" else full,
            }
        )
    return {k: np.array([i[k] for i in info], float) for k in info[0]}


def ridge(train, y, test):
    weights = np.linalg.solve(
        train.T @ train + np.eye(train.shape[1]), train.T @ (y - 0.5)
    )
    return np.clip(0.5 + test @ weights, 0, 1)


def predict(rows, task):
    from sklearn.ensemble import ExtraTreesClassifier

    d = features(rows, task)
    y = np.array([r["a_" + task] for r in rows], float)
    p = {k: d["raw"][:, j] for j, k in enumerate(["clova", "easyocr", "paddle"])}
    p.update(
        majority=(d["raw"].sum(1) >= 2).astype(float),
        any=(d["raw"].sum(1) >= 1).astype(float),
        human=y,
    )
    p["template"] = np.array(
        [
            0.5
            if "font" not in r
            else float(
                valid(r["font"]["predicted_char"])
                if task == "valid"
                else r["font"]["predicted_char"] == r["target"]
            )
            for r in rows
        ]
    )
    concepts = np.array([r["target"] for r in rows])
    old = np.array([r["group"] != "unaudited" for r in rows])
    for term in sorted(set(concepts)):
        test = concepts == term
        tr = ~test
        pred = {}
        for key in ["no_ocr", "ocr", "full", "informed"]:
            f = d[key]
            pred[key] = ridge(f[tr], y[tr], f[test])
        f = d["full"]
        pred["prior256"] = ridge(f[tr & old], y[tr & old], f[test])
        model = ExtraTreesClassifier(
            n_estimators=100,
            min_samples_leaf=4,
            max_features=1.0,
            max_depth=6,
            random_state=875,
        )
        model.fit(d["informed"][tr], y[tr])
        pred["trees"] = model.predict_proba(d["informed"][test])[:, 1]
        pred["fresh_trees"] = pred["trees"].copy()
        sub = ~old[test]
        if np.any(sub):
            model.fit(d["informed"][tr & ~old], y[tr & ~old])
            pred["fresh_trees"][sub] = model.predict_proba(d["informed"][test][sub])[
                :, 1
            ]
        for key, val in pred.items():
            p.setdefault(key, np.zeros(len(rows)))[test] = val
    return p


def targets(rows, task):
    return np.array([r.get("b_" + task, r["a_" + task]) for r in rows], float)


def weights(ids):
    targets, idx = np.unique(ids, return_inverse=True)
    k = len(targets)
    w = (
        np.random.default_rng(65)
        .multinomial(k, np.ones(k) / k, 5000)
        .astype(float)[:, idx]
    )
    return w / w.sum(1, keepdims=True)


def diff(w, v):
    return {
        "point": float(v.mean()),
        "ci95": np.quantile(w @ v, [0.025, 0.975]).tolist(),
    }


def summary(ys, probs, ids, paired=None):
    w = weights(ids)
    output = {}
    acc = {}
    brier = {}
    for k, s in probs.items():
        if s.ndim == 1:
            s = s[None, :]
        correct = (((s >= 0.5) == ys[None, :]).astype(float)).mean(axis=0)
        err = ((s - ys) ** 2).mean(axis=0)
        pos, neg = ys == 1, ys == 0
        bacc = (
            0.5 * (correct[pos].mean() + correct[neg].mean())
            if pos.any() and neg.any()
            else None
        )
        output[k] = {
            "hits": float(correct.sum()),
            "true_positive": float(correct[pos].sum()),
            "balanced_accuracy": bacc,
            "brier": float(err.mean()),
        }
        acc[k] = correct
        brier[k] = err
    deltas = {}
    for a, b in paired or []:
        if a in probs and b in probs:
            deltas[a + " minus " + b] = {
                "accuracy": diff(w, acc[a] - acc[b]),
                "brier": diff(w, brier[a] - brier[b]),
            }
    return {
        "n": len(ys),
        "positive": int(ys.sum()),
        "syllables": len(set(ids)),
        "results": output,
        "difference": deltas,
    }


def cohorts(rows):
    g = np.array([r["group"] for r in rows])
    return {
        "all300": np.ones(len(g), bool),
        "phase1256": g != "unaudited",
        "both87": g != "single",
        "fresh44": g == "unaudited",
        "cued43": g == "relabel",
    }


def report(rows, task, p):
    ids = np.array([r["target"] for r in rows])
    out = {}
    for k, m in cohorts(rows).items():
        auto = {key: v[m] for key, v in p.items()}
        if k == "all300" or k == "phase1256":
            y = auto.pop("human")
        else:
            y = targets(rows, task)[m]
        if k not in ("phase1256", "cued43"):
            auto.pop("template")
        out[k] = summary(
            y,
            auto,
            ids[m],
            [
                ("human", "full"),
                ("human", "paddle"),
                ("human", "fresh_trees"),
                ("human", "trees"),
                ("human", "informed"),
                ("trees", "majority"),
                ("full", "prior256"),
                ("full", "ocr"),
            ],
        )
    return out


def save(filename, report):
    fn = ROOT / filename
    if "--check" in sys.argv:

        def check(a, b):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for k in a:
                    check(a[k], b[k])
            elif a is None or isinstance(a, str):
                assert a == b
            else:
                np.testing.assert_allclose(a, b, atol=1e-6)

        check(report, json.loads(fn.read_text()))
    else:
        fn.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def main():
    rows = records()
    results = {}
    predictions = {}
    for task in ["valid", "match"]:
        p = predict(rows, task)
        predictions[task] = {k: v.tolist() for k, v in p.items()}
        results[task] = report(rows, task, p)
        for group, res in results[task].items():
            print(
                task,
                group,
                {k: v["hits"] for k, v in res["results"].items()},
                flush=True,
            )
    save("models.json", results)
    save("predictions.json", predictions)


if __name__ == "__main__":
    main()
