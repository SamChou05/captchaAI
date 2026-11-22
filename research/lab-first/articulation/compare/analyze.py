"""Predict actual Articraft release membership on records with two curator ratings."""

import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sources import fetch, partitions

RELEASE = "https://huggingface.co/api/datasets/camvsl/Articraft-10K/revision/3c79d5a05bb7cb6bf7bfee5e090176636ee3ac65"


def merge():
    rows = []
    for v in map(json.loads, Path("vlm.jsonl").read_text().splitlines()):
        folder = Path("records") / v["id"]
        checks = json.loads((folder / "native.json").read_text())
        physical = json.loads((folder / "measure.json").read_text())
        assert "error" not in physical and checks["compiled"]
        source = (folder / "model.py").read_text()
        prompt = (folder / "prompt.txt").read_text()
        rows.append(
            json.dumps(
                {
                    **v,
                    "checks": {
                        k: checks.get(k, 0) for k in ("passed", "warning", "failure", "note")
                    },
                    "physics": physical,
                    "source_length": len(source),
                    "prompt_length": len(prompt),
                },
                separators=(",", ":"),
            )
        )
    assert len(rows) == 446
    rows.sort()
    Path("scores.jsonl.gz").write_bytes(gzip.compress(("\n".join(rows) + "\n").encode(), mtime=0))


def dataset():
    fetch(RELEASE, Path("cam.json"))
    release = json.loads(Path("cam.json").read_text())
    assert release["sha"] == RELEASE.split("/")[-1]
    ids = {r["rfilename"].removesuffix(".tar.gz") for r in release["siblings"]}
    main, train = partitions()
    assert (len(main), len(train)) == (225, 272)
    assert all((r["record_id"] in ids) == (r["rating"] >= 4) for r in main + train)
    with gzip.open("scores.jsonl.gz", "rt") as f:
        scores = {r["id"]: r for r in map(json.loads, f)}
    rows = [r for r in train + main if r["record_id"] in scores]
    assert len(rows) == len(scores) == 446
    test = np.array([r["secondary_rating"] is not None for r in rows])
    assert test.sum() == 203
    return main, rows, [scores[r["record_id"]] for r in rows], test


def inputs(rows, scores):
    # Higher raw scores indicate higher estimated rejection risk.
    grade = softmax(np.array([r["rating"] for r in scores]), axis=1)
    reject = grade[:, :3].sum(axis=1)
    motion = np.array([r["motion"][1] - r["motion"][0] for r in scores])
    defect = np.array([r["defect"][0] - r["defect"][1] for r in scores])
    expected = grade @ np.arange(4, -1, -1)
    judged = np.c_[expected, reject, motion, defect]
    native = np.array(
        [[s["checks"][k] for k in ("passed", "warning", "failure", "note")] for s in scores]
    )
    keys = list(scores[0]["physics"])
    pr = np.array([[s["physics"][k] for k in keys] for s in scores])
    physics = np.c_[np.log1p(native), np.log1p(pr)]
    meta = np.array(
        [
            [
                datetime.fromisoformat(r["created_at"]).timestamp() / 86400,
                np.log1p(r["turn_count"] or 0),
                np.log1p(r["total_cost_usd"] or 0),
                np.log1p(s["source_length"]),
                np.log1p(s["prompt_length"]),
            ]
            for r, s in zip(rows, scores)
        ]
    )
    all_x = np.column_stack((physics, judged, meta))
    raw = {
        "random": np.zeros(len(rows)),
        "native_failed": 1 - native[:, 0],
        "sweep_penetration": pr[:, keys.index("depth_max")],
        "sweep_mean_depth": pr[:, keys.index("depth_mean")],
        "rest_depth": pr[:, keys.index("depth_at_rest")],
        "sweep_gap": pr[:, keys.index("adjacent_gap")],
        "qwen_grade": reject,
        "qwen_motion": motion,
        "qwen_discard": defect,
    }
    return raw, {"physics": physics, "visual": judged, "all": all_x}


def classify(rows, scores, test):
    raw, features = inputs(rows, scores)
    categories = np.array([[r["category_slug"]] for r in rows])
    types = (
        OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        .fit(categories[~test])
        .transform(categories)
    )
    bad = np.array([r["rating"] < 4 for r in rows])
    ordinal = np.array([5 - r["rating"] for r in rows])
    for name, v in features.items():
        x = StandardScaler().fit(v[~test]).transform(v).clip(-4, 4)
        x = np.c_[x, types]
        model = LogisticRegression(C=0.1).fit(x[~test], bad[~test])
        raw["fit_" + name] = model.predict_proba(x)[:, 1]
        if name == "all":
            ridge = Ridge(alpha=30).fit(x[~test], ordinal[~test])
            tree = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=8, random_state=29).fit(
                x[~test], ordinal[~test]
            )
            raw["ordinal"] = ridge.predict(x)
            raw["trees"] = tree.predict(x)
    raw = {k: v[test] for k, v in raw.items()}
    raw["ensemble"] = np.mean(
        [rankdata(raw[k]) for k in ("qwen_grade", "fit_all", "ordinal", "trees")], axis=0
    )
    return raw


def top(rate, k):
    # Fractional inclusion corresponds to uniform tie-breaking at the threshold.
    picked = np.zeros(len(rate))
    if k:
        cutoff = np.sort(rate)[-k]
        picked[rate > cutoff] = 1
        picked[rate == cutoff] = (k - picked.sum()) / np.sum(rate == cutoff)
    return picked


def metrics(risk, truth, k):
    return {
        "caught_at_matched_k": float(top(risk, k) @ truth),
        "caught_at_10pct": float(top(risk, round(0.1 * len(truth))) @ truth),
        "auroc": float(roc_auc_score(truth, risk)),
        "average_precision": float(average_precision_score(truth, risk)),
    }


def contingency(rows):
    missing = np.array([r["rating"] < 4 for r in rows])
    flag = np.array([r["secondary_rating"] < 4 for r in rows])
    return {
        "n": len(rows),
        "omitted": int(missing.sum()),
        "secondary_flagged": int(flag.sum()),
        "flagged_and_omitted": int((flag & missing).sum()),
        "flagged_and_released": int((flag & ~missing).sum()),
        "unflagged_and_omitted": int((~flag & missing).sum()),
        "accuracy_if_keep_all": float(1 - missing.mean()),
        "accuracy_if_follow_secondary": float((missing == flag).mean()),
        "distinct_rater_accounts": len(
            {r[k] for k in ("rated_by", "secondary_rated_by") for r in rows}
        ),
    }


def interval(row, truth, human, controls):
    keys = np.array([r["category_slug"] for r in row])
    categories = [np.flatnonzero(keys == s) for s in np.unique(keys)]
    rng = np.random.default_rng(19)
    distribution = {key: [] for key in controls}
    for _ in range(5000):
        ix = np.concatenate(
            [categories[s] for s in rng.integers(len(categories), size=len(categories))]
        )
        k = int(human[ix].sum())
        gain = human[ix] @ truth[ix]
        for key, s in controls.items():
            distribution[key].append((gain - top(s[ix], k) @ truth[ix]) * 100 / len(ix))
    return {k: np.quantile(diff, [0.025, 0.975]).tolist() for k, diff in distribution.items()}


def evaluate():
    main, rows, scores, test = dataset()
    models = classify(rows, scores, test)
    held = [r for r, b in zip(rows, test) if b]
    truth = np.array([r["rating"] < 4 for r in held], int)
    human = np.array([r["secondary_rating"] < 4 for r in held], int)
    k = human.sum()
    result = {
        "all": contingency(main),
        "compiled": contingency(held),
        "training": {
            "n": int((~test).sum()),
            "omitted": sum(1 for r, t in zip(rows, test) if not t and r["rating"] < 4),
        },
    }
    result["automated"] = {key: metrics(val, truth, k) for key, val in models.items()}
    result["human_flag"] = metrics(human, truth, k)
    result["human_stars"] = metrics(np.array([5 - r["secondary_rating"] for r in held]), truth, k)
    best = max(models, key=lambda key: result["automated"][key]["caught_at_matched_k"])
    result["gain_per_100_interval"] = interval(
        held, truth, human, {key: models[key] for key in ("ensemble", best)}
    )
    # Review only the model's highest risk candidates and discard if the second reviewer flags them.
    result["query_10pct"] = {}
    for key in ("ensemble", "sweep_penetration", "sweep_mean_depth"):
        retrieved = top(models[key], round(len(held) * 0.1))
        flagged = retrieved * human
        count = int(np.rint(flagged.sum()))
        result["query_10pct"][key] = {
            "queried": float(retrieved.sum()),
            "target_reject_in_queue": float(retrieved @ truth),
            "after_human_caught": float(flagged @ truth),
            "after_human_false_flags": float(flagged @ (1 - truth)),
            "automatic_at_same_final_count": float(top(models[key], count) @ truth),
        }
    result["native"] = {
        "failed_QC": int(models["native_failed"].sum()),
        "omitted_failed_QC": int(models["native_failed"] @ truth),
    }
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        merge()
    print(json.dumps(evaluate(), indent=2))
