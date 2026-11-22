"""Review-log audit, hinge-side baselines, blinded reader and small-label transfer."""

import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from fetch import CATEGORIES, WORK, readjson
from geometry import assets


def flag(row, stage, key):
    history = row[stage]
    if not history:
        return None
    x = str(history[-1].get(key)).lower()
    return {"true": True, "false": False}.get(x)


def logs(rows, stage):
    valid = [r for r in rows if r[stage]]
    times = [float(r[stage][-1]["time"]) for r in valid if r[stage][-1].get("time") != None]
    pairs = [(flag(r, stage, "isCorrected"), flag(r, stage, "required_postcorrection")) for r in valid]
    fields = Counter(",".join(a["fields"]) for r in valid for a in r[stage])
    return dict(
        objects=len(rows),
        with_log=len(valid),
        n_entries=sum(len(r[stage]) for r in valid),
        final_isCorrected=sum(z is True for z, _ in pairs),
        final_required_postcorrection=sum(z is True for _, z in pairs) if stage == "verification" else None,
        last_record_time_n=len(times),
        time_mean=np.mean(times) if times else None,
        p10_median_p90=np.percentile(times, [10, 50, 90]).tolist() if times else None,
        fields=fields,
    )


def subset(rows):
    return dict(
        joints=len(rows),
        objects=len(set(r["asset"] for r in rows)),
        valid=sum(r["candidate_valid"] for r in rows),
        near_pivot=sum(min(r["reference_error"]) <= 0.1 for r in rows),
        range_valid=sum(r["range_valid"][r["key"]] for r in rows),
        low_side_matches=sum(r["key"] == 0 for r in rows),
        outer_matches=sum(r["outer_pred"] == r["key"] for r in rows),
        rule_matches=sum(r["pred"] == r["key"] for r in rows),
        rule_valid=sum((r["pred"] == r["key"]) and r["candidate_valid"] for r in rows),
    )


def metric(cases):
    qwen = np.array([x["qwen"] for x in cases])
    gold = np.array([x["gold"] for x in cases])
    return dict(
        joints=len(cases),
        objects=len(set(x["asset"] for x in cases)),
        rule=sum(x["rule"] for x in cases),
        qwen=int(((qwen >= 0.5) == gold).sum()),
        qwen_brier=float(((qwen - gold) ** 2).mean()),
        codex=sum(x["reader"] for x in cases),
        reader_reports_cue=sum(x["cue"] for x in cases),
    )


def packet(hinges, data):
    lookup = {r["id"]: r for r in hinges}
    predicted = {r["id"]: r for r in map(json.loads, Path("qwen.jsonl").read_text().splitlines())}
    reader = {r[0]: r for r in csv.reader(Path("reader.csv").open())}
    assert set(data) == set(predicted) == set(reader)
    cases = []
    for uid, g in data.items():
        row = lookup[g["source"]]
        observed = reader[uid]
        cases.append(
            dict(
                uid=uid,
                asset=row["asset"],
                source=row["id"],
                gold=g["pivot_match"] == "A",
                eligible=row["candidate_valid"],
                uncued=row["cause"] == "default",
                rule=row["pred"] == row["key"],
                qwen=predicted[uid]["prob_a"],
                reader=observed[1] == g["pivot_match"],
                cue=bool(int(observed[3])),
            )
        )
    valid = [r for r in cases if r["eligible"]]
    return dict(
        all=metric(cases),
        eligible=metric(valid),
        cued=metric([r for r in valid if not r["uncued"]]),
        uncued=metric([r for r in valid if r["uncued"]]),
        uncued_cases=[r for r in cases if r["uncued"]],
    )


def features(row):
    return [
        1.0,
        (2 * row["pred"] - 1) if row["cause"] != "default" else 0,
        np.clip(row["outer_offset"], -1, 1),
        row["handle_offset"],
        row["hinge_offset"],
        float(row["cause"] == "default"),
        *[float(cat == row["category"]) for cat in CATEGORIES],
    ]


def interval(diff, assets):
    _, idx = np.unique(assets, return_inverse=True)
    x = np.bincount(idx, weights=diff)
    n = np.bincount(idx)
    boot = np.random.default_rng(329).integers(len(x), size=(4000, len(x)))
    score = x[boot].sum(1) / n[boot].sum(1)
    return (100 * np.percentile(score, [2.5, 97.5])).tolist()


def transfer(hinges, budget=16, repeats=100):
    data = [t for t in hinges if t["candidate_valid"]]
    x = np.array([features(t) for t in data])
    truth = np.array([t["key"] for t in data])
    rule = np.array([t["pred"] for t in data])
    assets = np.array([t["asset"] for t in data])
    group = np.array([t["source"] for t in data])
    rng = np.random.default_rng(907)
    scores = np.zeros((len(data), 2))
    y = 2 * np.stack([truth, rule], axis=1) - 1
    for src in np.unique(group):
        heldout = np.flatnonzero(group == src)
        training = np.unique(assets[group != src])
        assert len(training) >= budget
        for k in range(repeats):
            selected = rng.choice(training, budget, replace=False)
            choices = [rng.choice(np.flatnonzero(assets == t)) for t in selected]
            a = x[choices]
            coeff = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y[choices])
            preds = x[heldout] @ coeff > 0
            scores[heldout] += preds == truth[heldout, None]
    scores /= repeats
    delta = scores[:, 0] - scores[:, 1]
    raw = scores[:, 0] - (rule == truth)
    return dict(
        budget=budget,
        repeats=repeats,
        test_joints=len(data),
        test_assets=len(set(assets)),
        test_sources=len(set(group)),
        approved_accuracy_pct=100 * scores[:, 0].mean(),
        pseudo_accuracy_pct=100 * scores[:, 1].mean(),
        direct_rule_pct=100 * np.mean(rule == truth),
        gain_vs_pseudo_pp=100 * delta.mean(),
        interval_vs_pseudo=interval(delta, assets),
        gain_vs_direct_pp=100 * raw.mean(),
        interval_vs_direct=interval(raw, assets),
    )


def inputs():
    cache = Path("snapshot.json.gz")
    if cache.exists() and "--snapshot" not in sys.argv:
        return json.loads(gzip.decompress(cache.read_bytes()))
    models = [
        dict(
            id=r["id"],
            n_joints=len(r["joints"]),
            mesh_available=r["mesh_available"],
            verification=r["verification"],
            correction=r["correction"],
        )
        for r in assets()
    ]
    keep = (
        "id",
        "asset",
        "source",
        "category",
        "candidate_valid",
        "reference_error",
        "range_valid",
        "outer_pred",
        "outer_offset",
        "handle_offset",
        "hinge_offset",
        "cause",
        "key",
        "pred",
    )
    joints = [{k: v[k] for k in keep} for v in readjson(WORK / "hinges.json")]
    snapshot = dict(
        models=models, hinges=joints, types=readjson(WORK / "counts.json"), key=readjson("packet/key.json")
    )
    if "--snapshot" in sys.argv:
        cache.write_bytes(gzip.compress(json.dumps(snapshot, allow_nan=False).encode(), mtime=0))
    return snapshot


def analyze():
    data = inputs()
    models = data["models"]
    hinges = data["hinges"]
    lookup = {r["id"]: r for r in models}
    stages = {stage: logs(models, stage) for stage in ("correction", "verification")}
    paired = Counter()
    for m in models:
        first = flag(m, "correction", "isCorrected")
        later = flag(m, "verification", "required_postcorrection")
        paired[f"initial {first}, final postcorrection {later}"] += 1
    all_types = data["types"]
    by_flag = {
        str(z): subset(
            [t for t in hinges if flag(lookup[t["asset"]], "verification", "required_postcorrection") is z]
        )
        for z in (True, False)
    }
    return dict(
        objects=len(models),
        joints=sum(r["n_joints"] for r in models),
        glbs=sum(r["mesh_available"] for r in models),
        stages=stages,
        paired=paired,
        types=all_types,
        hinges=subset(hinges),
        eligible=subset([r for r in hinges if r["candidate_valid"]]),
        by_cue={
            tag: subset([x for x in hinges if x["cause"] == tag]) for tag in ("handle", "outer", "default")
        },
        by_verification_flag=by_flag,
        reader=packet(hinges, data["key"]),
        transfer=transfer(hinges),
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
