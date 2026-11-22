"""Test whether a batch of one-off ratings transfers to other people and domains."""

import json
import sys

import numpy as np

from analyze import ASK, NOW, load
from prepare import RATINGS, ROOT, read


def response(y):
    return np.stack([ASK[y], NOW[y]], axis=-1)


def raw(p):
    return np.stack([p @ ASK, p @ NOW], axis=-1)


def features(packet, probabilities, which):
    ratings = []
    for item in packet:
        profile = item["profile"]
        concerned = profile["concern_domain"]
        row = [(int(profile[k]) - 3) / 2 for k in RATINGS]
        row.extend([int(item[which]["domain"] in concerned), len(concerned) / 8])
        ratings.append(row)
    return np.column_stack((np.ones(len(packet)), probabilities, ratings))


def predict(x, y, test):
    # Batch over the 100 different allocations.
    penalty = np.eye(x.shape[-1]) * 5
    penalty[0, 0] = 0
    transpose = x.swapaxes(-1, -2)
    coef = np.linalg.solve(transpose @ x + penalty, transpose @ y)
    return np.clip(test @ coef, 0, 1)


def evaluate():
    _, keys, packet, codex, qwen = load()
    target = read(ROOT / "qwen_target.jsonl")
    n = len(keys)
    samples = 100
    seedp = np.array([p["probs"] for p in qwen])
    targetp = np.array([p["none"] for p in target])
    humans = response(np.array([k["seed_y"] for k in keys]))
    codexp = np.array([[x["ask"], x["now"]] for x in codex]) / 9
    seed_labels = {
        "human": humans,
        "codex": codexp,
        "qwen": raw(seedp),
        "neutral": np.full((n, 2), 0.5),
    }
    y = response(np.array([k["target_y"] for k in keys]))
    xs = features(packet, seedp, "seed")
    xt = features(packet, targetp, "target")
    seed_domain = np.array([p["seed"]["domain"] for p in packet])
    test_domain = np.array([p["target"]["domain"] for p in packet])
    fold = np.array([k["fold"] for k in keys])
    methods = (
        ["public", "raw_qwen"]
        + list(seed_labels)
        + ["public_plus_" + k for k in seed_labels]
    )
    out = {k: np.full((samples, n, 2), np.nan) for k in methods}
    out["raw_qwen"][:] = raw(targetp)
    rng = np.random.default_rng(2501)
    for f in range(5):
        for d in np.unique(test_domain[fold == f]):
            test = (fold == f) & (test_domain == d)
            ds = np.where((fold != f) & (seed_domain != d))[0]
            dt = np.where((fold != f) & (test_domain != d))[0]
            seeds = np.array(
                [rng.choice(ds, size=32, replace=False) for _ in range(samples)]
            )
            pools = np.array(
                [rng.choice(np.setdiff1d(dt, s), size=32, replace=False) for s in seeds]
            )
            out["public"][:, test] = predict(xt[pools], y[pools], xt[test])
            combined = np.concatenate([xs[seeds], xt[pools]], axis=1)
            for key, labels in seed_labels.items():
                out[key][:, test] = predict(xs[seeds], labels[seeds], xt[test])
                answers = np.concatenate([labels[seeds], y[pools]], axis=1)
                out["public_plus_" + key][:, test] = predict(
                    combined, answers, xt[test]
                )
    assert all(np.isfinite(p).all() for p in out.values())
    # Round numerical noise around 0.5 for the neutral model.
    stats = {
        k: {
            "accuracy": ((np.round(p, 12) > 0.5) == y).mean(0),
            "brier": ((p - y) ** 2).mean(0),
        }
        for k, p in out.items()
    }
    contrasts = [
        ("human", "codex"),
        ("human", "qwen"),
        ("human", "neutral"),
        ("human", "public"),
        ("public_plus_human", "public"),
        ("public_plus_human", "public_plus_codex"),
        ("public_plus_human", "public_plus_qwen"),
        ("public_plus_human", "public_plus_neutral"),
    ]
    boot = rng.integers(n, size=(10000, n))
    report = {}
    for bit, name in enumerate(["ask", "now"]):
        entry = {
            "n": n,
            "positive": int(y[:, bit].sum()),
            "metrics": {},
            "contrasts": {},
        }
        for method, values in stats.items():
            entry["metrics"][method] = {k: v[:, bit].mean() for k, v in values.items()}
        for a, b in contrasts:
            delta = {}
            for metric in ["accuracy", "brier"]:
                v = stats[a][metric][:, bit] - stats[b][metric][:, bit]
                delta[metric] = {
                    "delta": v.mean(),
                    "ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
                }
            entry["contrasts"][a + " minus " + b] = delta
        report[name] = entry
    return report


if __name__ == "__main__":
    result = evaluate()
    path = ROOT / "unlinked.json"
    if "--check" in sys.argv:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(result["ask"]["metrics"])
