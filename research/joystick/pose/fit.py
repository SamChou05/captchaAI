"""Fit from requested commands and export compact full-clip and window scores."""

import argparse
import csv
import gzip
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ranking"), str(ROOT / "readers")]
from commands import predict, rows
from design import CODES, SIDES, eligible, table
from score import ARCHIVE


def write(path, records):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    path.write_bytes(gzip.compress(out.getvalue().encode(), mtime=0))


def index(features):
    return {
        (pid, side): i
        for i, (pid, side) in enumerate(
            zip(features["pair_id"], features["side"], strict=True)
        )
    }


def full_scores(flow, models):
    """Use ranking/commands.py's exact forest and folds with pose in place of flow."""
    ids = flow["ids"]
    tables = {}
    for key in ("flow", "small", "large"):
        if key == "flow":
            probs = flow["probs"]
        else:
            poses = models[key]
            ix = index(poses)
            idx = np.array([[ix[pid, s] for s in SIDES] for pid in ids])
            prepared = {
                k: flow[k] for k in ["groups", "split", "fold", "tokens", "actions"]
            }
            prepared["x"] = poses["full"][idx]
            probs = predict(prepared)
            if key == "large":
                tables["geometry_hits"] = np.rint(poses["geometry"][idx] * 23).astype(
                    int
                )
        req = flow["actions"]
        assert probs.shape == (760, 2, 23, 32)
        tables[key] = (
            np.take_along_axis(probs, req[..., None], axis=-1).squeeze(-1).mean(axis=-1)
        )
        tables[key + "_hits"] = (probs.argmax(axis=-1) == req).sum(-1)
    result = []
    for i, pid in enumerate(ids):
        row = {"pair_id": pid, "group_id": flow["groups"][i], "split": flow["split"][i]}
        for key, values in tables.items():
            for j, side in enumerate(SIDES):
                row[f"{key}_{side}"] = values[i, j]
        result.append(row)
    return result


def classify(triples, train, feature, group, source):
    """Fit on opening commands, then apply to held-out windows of any position."""
    tokens = list(CODES)
    keys = train + triples
    x = np.array([feature[k] for k in keys])
    fold = np.array(
        [
            int(hashlib.sha256(group[pid].encode()).hexdigest()[:8], 16) % 5
            for pid, _, _ in keys
        ]
    )
    y = np.array(
        [tokens.index(source[pid]["actions"][start // 8]) for pid, _, start in keys]
    )
    n = len(train)
    preds = np.zeros((len(triples), 8))
    for i in range(5):
        fit = fold[:n] != i
        test = fold[n:] == i
        forest = ExtraTreesClassifier(
            n_estimators=96,
            min_samples_leaf=4,
            max_features=0.7,
            class_weight="balanced",
            random_state=3121,
        )
        forest.fit(x[:n][fit], y[:n][fit])
        preds[np.ix_(test, forest.classes_)] = forest.predict_proba(x[n:][test])
    for (pid, side, start), probs, asked in zip(triples, preds, y[n:], strict=True):
        yield {
            "pair_id": pid,
            "side": side,
            "start": start,
            "command": CODES[tokens[asked]],
            "predicted": CODES[tokens[probs.argmax()]],
            "requested_p": round(float(probs[asked]), 12),
        }


def short_scores(poses, flow, source):
    group = dict(zip(flow["ids"], flow["groups"], strict=True))
    panels = rows(ARCHIVE)
    excluded = {group[r["pair_id"]] for r in panels}
    panel = [(r["pair_id"], r["side"], r["start"]) for r in panels]
    feature = {
        (pid, side, 0): poses["prefix"][i] for (pid, side), i in index(poses).items()
    }
    other = []
    for (pid, side, start), vec in zip(poses["windows"], poses["later"], strict=True):
        k = (pid, side, int(start))
        feature[k] = vec
        if group[pid] not in excluded:
            other.append(k)
    train = [
        k
        for k in feature
        if not k[2] and group[k[0]] not in excluded and eligible(source[k[0]])
    ]
    assert len(train) == 670 and len(panel) == 452 and len(other) == 662
    result = list(classify(panel, train, feature, group, source))
    # The post-hoc late-window check restricts both fitting and scoring to
    # eligible clips with at least three sustained single-axis commands.
    start = [(pid, side, 0) for pid, side, _ in other]
    result.extend(classify(start + other, start, feature, group, source))
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("source", type=Path)
    args.add_argument("flow", type=Path, help="base.npz output of ranking/commands.py")
    args.add_argument(
        "work", type=Path, help="External directory with both pose feature arrays"
    )
    a = args.parse_args()
    with np.load(a.flow) as src:
        flow = dict(src)
    models = {}
    for key in ["large", "small"]:
        with np.load(a.work / f"{key}_features.npz") as src:
            models[key] = dict(src)
    pairs = full_scores(flow, models)
    windows = short_scores(models["large"], flow, table(a.source, "manifest"))
    gold = table(a.source, "labels")
    for row in pairs:
        row["preference"] = gold[row["pair_id"]]["action"]
    write(a.work / "pairs.csv.gz", pairs)
    write(a.work / "windows.csv.gz", windows)


if __name__ == "__main__":
    main()
