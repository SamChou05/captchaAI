"""Estimate the incremental value of observing 1 or 3 votes about a particular output pair."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import read_sheet
from graph import load
from screen import clusters, rate


def records(folder, latent):
    c, _, edges = load()
    order = json.loads(Path("order.json").read_text())
    with open("events.tsv") as f:
        target = {order[int(k)]: v for k, v, _ in csv.reader(f, delimiter="\t")}
    packet = json.loads((folder / "outcome.json").read_text())
    first = read_sheet(packet, folder / "outcome/answers.txt")
    second = read_sheet(packet, folder / "outcome/second.txt")
    blind = read_sheet(packet, folder / "ratings/answers.txt")
    ref = read_sheet(packet, folder / "reference/answers.txt")
    desc = json.loads((folder / "descriptors.json").read_text())
    q = {
        r["id"]: r["p_yes"]
        for r in map(json.loads, (folder / "qwen.jsonl").read_text().splitlines())
    }

    def feature(r, i):
        extra = (
            [
                latent[str(i)][k]
                for k in (
                    "wmreward",
                    "latent_reference",
                    "latent_reference_motion",
                    "physics_iq_motion",
                )
            ]
            if latent
            else []
        )
        yes = q[i] if target[r] == "Y" else 1 - q[i]
        return np.array(
            [yes, *desc[str(i)]["reference"], int(blind[i]), int(ref[i]), *extra]
        )

    rows = []
    for r, a, b in json.loads((folder / "cases.json").read_text()):
        decisive = (
            all(first[i] == second[i] and first[i] in "YN" for i in [a, b])
            and first[a] != first[b]
        )
        t = int(first[a] == target[r]) if decisive else None
        prompt, g1 = c["meta"][a]
        g2 = c["meta"][b][1]
        generator = np.eye(len(c["models"]))[g1] - np.eye(len(c["models"]))[g2]
        x, y, u, v = edges[a][b]
        rows.append(
            {
                "real": r,
                "prompt": prompt,
                "generator": generator,
                "x": feature(r, a) - feature(r, b),
                "blind": (x, x + y),
                "ref": (u, u + v),
                "event": (t, 1) if decisive else None,
            }
        )
    return rows


def joint(row, source, k, outcome):
    """Conditional held-out outcome and probability for each possible input count."""
    wins, total = row[outcome]
    if k == 0:
        yield 1.0, 0.0, wins / total
        return
    h, n = row[source]
    assert n > k
    for j in range(k + 1):
        mass = math.comb(h, j) * math.comb(n - h, k - j) / math.comb(n, k)
        if mass:
            target = (wins - j) / (total - k) if source == outcome else wins / total
            yield mass, 2 * j / k - 1, target


def predict(rows, source, k, outcome, mode):
    ix, folds, features, weights, answers = [], [], [], [], []
    for i, row in enumerate(rows):
        for mass, vote, target in joint(row, source, k, outcome):
            ix.append(i)
            folds.append(row["prompt"] % 5)
            x = row["x"]
            if mode == "qwen":
                x = x[:1]
            if mode == "full":
                x = np.r_[x, row["generator"]]
            features.append(np.r_[x, vote] if k else x)
            weights.append(mass)
            answers.append(target)
    x = np.stack(features)
    folds = np.array(folds)
    w = np.array(weights)
    y = np.array(answers)
    pred = np.zeros(len(y))
    for fold in np.unique(folds):
        train = folds != fold
        scale = np.maximum(
            np.sqrt(np.average(x[train] ** 2, axis=0, weights=w[train])), 1e-6
        )
        # Rare generator identities get proportionally more shrinkage.
        if mode == "full":
            count = len(rows[0]["x"])
            scale[count : count + len(rows[0]["generator"])] = 1
        z = x[train] / scale
        zw = z * w[train, None]
        beta = np.linalg.solve(
            z.T @ zw + 10 * np.eye(z.shape[1]), zw.T @ (y[train] - 0.5)
        )
        pred[~train] = np.clip(0.5 + (x[~train] / scale) @ beta, 0, 1)
    pick = np.sign(pred - 0.5)
    accuracy = 0.5 + pick * (y - 0.5)
    brier = y * (1 - pred) ** 2 + (1 - y) * pred**2
    return {
        "accuracy": np.bincount(ix, weights=w * accuracy),
        "brier": np.bincount(ix, weights=w * brier),
    }


def evaluate(rows, outcome):
    rows = [r for r in rows if r[outcome] is not None]
    group = clusters([r["prompt"] for r in rows])
    sources = Counter(r["real"] for r in rows)
    w = np.array([1 / sources[r["real"]] for r in rows])
    results = {"n": len(rows), "scenes": len(sources)}
    for mode in ("qwen", "vision", "full"):
        baseline = predict(rows, None, 0, outcome, mode)
        key = {"auto": {name: rate(w * v, w, group) for name, v in baseline.items()}}
        for k in (1, 3):
            for source in ("blind", "ref"):
                pred = predict(rows, source, k, outcome, mode)
                key[f"{source}{k}"] = {
                    name: rate(w * (v - baseline[name]), w, group)
                    for name, v in pred.items()
                }
        results[mode] = key
    return results


if __name__ == "__main__":
    latent = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else {}
    data = records(Path("extended"), latent)
    print(
        json.dumps({k: evaluate(data, k) for k in ("blind", "ref", "event")}, indent=2)
    )
