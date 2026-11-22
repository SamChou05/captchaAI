"""System-template and VLM checks on illustrated examples and programmatic edits."""

import csv
import json

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from analysis import save
from data import ROOT, read, records, valid


def fit(x, label, test):
    w = np.where(label, 0.5 / label.mean(), 0.5 / (1 - label.mean()))
    left = x.T * w
    coef = np.linalg.solve(left @ x + np.eye(x.shape[1]), left @ (label - 0.5))
    return 0.5 + test @ coef


def main():
    meta = json.loads((ROOT / "visual_manifest.json").read_text())
    t = {r["id"]: r for r in read(ROOT / "geometry.jsonl")}
    q = {r["id"]: r for r in read(ROOT / "qwen.jsonl")}
    assert len(t) == len(q) == len(meta) == 592
    public = {r["id"]: r for r in records()}
    keys = [r["id"] for r in meta]
    artificial = np.array([r["source"] == "synthetic" for r in meta])
    target = np.array([r["target"] for r in meta])
    clean = np.array([r.get("kind") == "control" for r in meta])
    names = {
        k: json.loads((ROOT / (k + ".json")).read_text())
        for k in ["qwen_reading", "gemma_reading"]
    }
    for path in ["author_aware.csv", "blind.csv"]:
        if (ROOT / path).exists():
            with (ROOT / path).open() as f:
                names[path[:-4]] = dict(csv.reader(f))
    labels = {}
    for task in ["valid", "match"]:
        y = np.array(
            [
                public[r["original"]]["a_" + task] if not s else is_clean
                for r, s, is_clean in zip(meta, artificial, clean, strict=True)
            ]
        )
        preds = {}
        dims = []
        for key in keys:
            r = t[key]
            features = [
                1.0,
                (r["score"] - 0.8) * 5.0,
                min(1, 10 * r["margin"]),
                r["font_agreement"] / 3,
                2 * r["unexplained"],
                2 * r["missing"],
            ]
            if task == "match":
                features.append((r["target_score"] - 0.8) * 5.0)
            dims.append(features)
        x = np.array(dims)
        vlm = np.array([q[k][task][0] - q[k][task][1] for k in keys])
        preds["qwen"] = expit(vlm)
        preds["always_reject"] = np.zeros(len(y))
        preds["nearest"] = np.array(
            [
                True if task == "valid" else t[k]["reading"] == g
                for k, g in zip(keys, target, strict=True)
            ],
            float,
        )
        for s in sorted(set(target)):
            testing = target == s
            fitting = ~testing & artificial
            for name, z in [
                ("font_gate", x),
                ("font_vlm_gate", np.column_stack([x, np.tanh(vlm / 4)])),
            ]:
                preds.setdefault(name, np.zeros(len(y)))[testing] = fit(
                    z[fitting], y[fitting], z[testing]
                )
        for name, words in names.items():
            preds[name] = np.array(
                [
                    valid(words.get(k)) if task == "valid" else words.get(k) == s
                    for k, s in zip(keys, target, strict=True)
                ],
                float,
            )
        out = {}
        for typ, mask in [
            ("synthetic", artificial),
            ("real", ~artificial),
            ("gif", np.array([r["source"] == "gif" for r in meta])),
        ]:
            stats = {}
            pos = y[mask]
            for k, val in preds.items():
                if typ == "synthetic" and k in names:
                    continue
                pred = val[mask] >= 0.5
                good = pred == pos
                res = {
                    "hits": int(good.sum()),
                    "accepted": int(pred.sum()),
                    "true_positives": int(sum(pred & pos)),
                    "balanced": 0.5 * (good[pos].mean() + good[~pos].mean()),
                    "auc": roc_auc_score(pos, val[mask]),
                }
                if typ == "synthetic":
                    original = {
                        (r["font"], r["target"]): val[i]
                        for i, r in enumerate(meta)
                        if clean[i]
                    }
                    pair = np.array(
                        [
                            original[r["font"], r["target"]] - val[i]
                            for i, r in enumerate(meta)
                            if artificial[i] and not clean[i]
                        ]
                    )
                    res["pair_wins"] = int(sum(pair > 0))
                    res["pair_ties"] = int(sum(pair == 0))
                stats[k] = res
            out[typ] = {
                "n": int(mask.sum()),
                "positives": int(pos.sum()),
                "results": stats,
            }
        labels[task] = out
    save("vision.json", labels)
    for k, v in labels.items():
        print(k, v["real"])


if __name__ == "__main__":
    main()
