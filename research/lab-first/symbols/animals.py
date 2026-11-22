"""Test whether tapped wrong meanings predict how new museum visitors read drawings."""

import csv
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from analyze import clustered_bootstrap, ids, predictions
from prepare import WORK, fetch

REV = "36fde040913d7c9615c5fe851fa22b4c04e78236"
LABELS = ["bird", "dog", "fish", "rabbit", "dont_know"]
BASE = f"https://raw.githubusercontent.com/brialorelle/drawing_production_and_recognition/{REV}/"
FILES = {
    "animals.csv": "data/recognition_data/behavioral_data/animalgame.csv",
    "vgg.csv": "data/recognition_data/model_classifications/classification-outputs-animalgame_C_0.1_560.csv",
    "animals.zip": "experiments/recognition/balanced_sketches_renamed.zip",
}


def ensure(render):
    WORK.mkdir(exist_ok=True)
    for local, remote in FILES.items():
        if render or local.endswith(".csv"):
            fetch((BASE + remote, WORK / local))


def code(name):
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def render():
    ensure(True)
    path = WORK / "animals"
    path.mkdir(exist_ok=True)
    with zipfile.ZipFile(WORK / "animals.zip") as z:
        for f in z.namelist():
            if f.endswith(".png"):
                im = Image.open(z.open(f)).convert("RGBA")
                canvas = Image.new("RGB", im.size, "white")
                canvas.paste(im, mask=im.getchannel("A"))
                canvas.resize((320, 320)).save(path / f"{code(f)}.png")
    assert len(list(path.glob("*.png"))) == 560


def materials():
    ensure(False)
    with (WORK / "animals.csv").open() as f:
        raw = list(csv.DictReader(f))
    # Independent QC on photo trials, no truncation of measured sketch RT.
    check = defaultdict(list)
    data = defaultdict(lambda: [[], []])
    for r in raw:
        if r["producer_age"] == "photo":
            check[r["sessionId"]].append(r["intended_category"] == r["clicked_category"])
    for r in raw:
        if r["producer_age"] == "photo" or r["recognizer_age"] in ("adult", "age2"):
            continue
        who = r["sessionId"]
        if len(check[who]) < 4 or np.mean(check[who]) < 0.75:
            continue
        split = int(code(who), 16) % 2
        data[r["sketch_path"]][split].append((LABELS.index(r["clicked_category"]), who, float(r["RT"])))
    with (WORK / "vgg.csv").open() as f:
        vgg = {
            (r["session_id"], r["target_label"]): [float(r[t + "_prob"]) for t in LABELS[:4]]
            for r in csv.DictReader(f)
        }
    qwen = predictions("qwen_animals.jsonl")
    assert len(qwen) == 560 and len(vgg) == 560
    rows = []
    for image, (votes, tests) in sorted(data.items()):
        if len(votes) < 2 or not tests:
            continue
        assert len({x[1] for x in votes + tests}) == len(votes) + len(tests)
        name = Path(image).stem
        author = name.split("_cdm_")[1]
        target = name.split("_")[0]
        model = np.array(qwen[code(image)])
        net = np.array(vgg[author, target])
        key = LABELS.index(target)
        base = np.r_[1, np.eye(4)[key], model / 4, softmax(model), net]
        rows.append(
            dict(
                artist=author,
                fold=int(code(author), 16) % 5,
                base=base,
                votes=votes,
                tests=tests,
                key=key,
                model=int(model.argmax()),
                net=int(net.argmax()),
            )
        )
    return rows


def feature(row, seen, kind):
    x = row["base"]
    success = seen == row["key"]
    if kind != "auto":
        x = np.r_[x, success * np.eye(4)[row["key"]]]
    if kind == "identity":
        x = np.r_[x, (1 - success) * np.eye(5)[seen]]
    return x


def estimate(rows, kind):
    # Every donor acts once as the single extra tap; train to predict a
    # different donor’s answer to the same drawing. No test clicks enter fit.
    x, y, weights, fold = [], [], [], []
    for row in rows:
        votes = row["votes"]
        counts = np.bincount([j for j, _, _ in votes], minlength=5)
        for j in np.where(counts > 0)[0]:
            x.append(feature(row, j, kind))
            y.append((counts - np.eye(5)[j]) / (len(votes) - 1))
            weights.append(counts[j] / len(votes))
            fold.append(row["fold"])
    x, y, wt, fold = map(np.array, (x, y, weights, fold))
    preds = np.empty((len(rows), 5, 5))
    for f in range(5):
        keep = fold != f
        train, target, w = x[keep], y[keep], wt[keep]

        def loss(p):
            logits = train @ p.reshape(-1, 5)
            value = w @ (logsumexp(logits, axis=1) - (target * logits).sum(1)) + 0.5 * (p @ p)
            grad = (train.T @ (w[:, None] * (softmax(logits, axis=1) - target))).ravel() + p
            return value, grad

        sol = minimize(loss, np.zeros(5 * x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=300))
        assert sol.success
        for i, row in enumerate(rows):
            if row["fold"] == f:
                for j in range(5):
                    preds[i, j] = softmax(feature(row, j, kind) @ sol.x.reshape(-1, 5))
    return preds


def analyze():
    rows = materials()
    forecasts = {kind: estimate(rows, kind) for kind in ("auto", "binary", "identity")}
    observations = []
    confusions = np.zeros((4, 5), int)
    for i, row in enumerate(rows):
        key = row["key"]
        votes = [j for j, _, _ in row["votes"]]
        for click, reader, ms in row["tests"]:
            truth = np.eye(5)[click]
            confusions[key, click] += 1
            losses = [np.mean(np.sum((p[i, votes] - truth) ** 2, axis=1)) for p in forecasts.values()]
            observations.append(
                (row["artist"], reader, ms, click == key, row["model"] == key, row["net"] == key, losses)
            )
    artist, reader, ms, correct, qwen, vgg, losses = zip(*observations)
    a, r = ids(artist), ids(reader)
    losses = np.array(losses)
    boot = clustered_bootstrap(a, r, losses, np.ones((len(r), 1)))
    diff = {}
    for left, right in [(2, 0), (2, 1), (1, 0)]:
        pair = list(forecasts)[left] + "_minus_" + list(forecasts)[right]
        diff[pair] = dict(
            delta=np.mean(losses[:, left] - losses[:, right]),
            interval=np.percentile(boot[:, left] - boot[:, right], [2.5, 97.5]).tolist(),
        )
    donors = {v[1] for row in rows for v in row["votes"]}
    assert not donors.intersection(reader)
    return dict(
        drawings=len(rows),
        artists=len(set(artist)),
        donor_sessions=len(donors),
        donor_clicks=sum(len(row["votes"]) for row in rows),
        test_sessions=len(set(reader)),
        test_clicks=len(reader),
        mean_brier=dict(zip(forecasts, losses.mean(0))),
        brier_diff=diff,
        labels=LABELS,
        confusions=confusions.tolist(),
        human_pct=np.mean(correct) * 100,
        median_seconds=np.median(ms) / 1000,
        qwen_pct=np.mean(qwen) * 100,
        vgg_pct=np.mean(vgg) * 100,
    )


if __name__ == "__main__":
    if "--render" in sys.argv:
        render()
    else:
        print(json.dumps(analyze(), indent=2, allow_nan=False))
