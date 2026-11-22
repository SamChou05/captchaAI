"""Expected independent audience rating of the selected caption in each four-way shortlist."""

import json
from math import comb
from pathlib import Path

import numpy as np

TAPS = [1, 3, 8, 32]
DRAWS = 100


def load(cold):
    path = "raw_cold.json" if cold else "raw_counts.json"
    rows = json.loads(Path(path).read_text())
    ids = list(dict.fromkeys(r["contest"] for r in rows))
    expert = json.loads(Path("cold_expert.json" if cold else "expert.json").read_text())
    codex = json.loads(Path("readers.json").read_text())["cold" if cold else "primary"]
    assert len(ids) == len(expert) == len(codex)
    for i, c in enumerate(ids):
        block = [r for r in rows if r["contest"] == c]
        assert len(codex[i]) == len(block) == len(expert[str(c)])
        for r, model, read in zip(block, expert[str(c)], codex[i]):
            r["specialist"] = model
            r["codex"] = int(read)
    Path("cold_ratings.json" if cold else "ratings.json").write_text(
        json.dumps(rows, separators=(",", ":"))
    )


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def fit(x, y):
    x = x.reshape(-1, x.shape[-1])
    y = y.ravel()
    sd = np.maximum(x.std(axis=0), 0.001)
    z = x / sd
    return np.linalg.solve(z.T @ z + np.eye(len(sd)), z.T @ y) / sd


def metric(score, actual):
    # Under uniform random four-caption subsets, allocate a tie uniformly.
    n = score.shape[-1]
    choose = np.array([comb(k, 4) for k in range(n + 1)]) / comb(n, 4)
    diff = score[..., None] - score[..., None, :]
    lower = (diff > 0).sum(axis=-1)
    eq = (diff == 0).sum(axis=-1)
    weights = (choose[lower + eq] - choose[lower]) / eq
    assert np.allclose(weights.sum(axis=-1), 1)
    return (weights[..., None] * actual).sum(axis=-2)


def votes(counts, rng):
    mask = counts.reshape(-1, 3)
    out = []
    for ar in mask:
        chosen = rng.choice(ar.sum(), min(32, ar.sum()), replace=False)
        ys = 1 + np.searchsorted(np.cumsum(ar), chosen, side="right")
        out.append([ys[:k].mean() for k in TAPS])
    return np.array(out).reshape((*counts.shape[:2], 4))


def estimates(rows):
    ids = list(dict.fromkeys(r["contest"] for r in rows))
    nc = len(ids)

    def field(name):
        return np.array([[r[name] for r in rows if r["contest"] == cid] for cid in ids])

    inp = field("input")
    cold = field("cold") if "cold" in rows[0] else None
    ref = field("reference")
    reference_mean = (ref @ np.array([1, 2, 3])) / ref.sum(axis=2)
    actual = np.stack((reference_mean, ref[:, :, 2] / ref.sum(axis=2)), axis=-1)
    fields = {
        "specialist": field("specialist"),
        "codex": field("codex"),
        "length": np.log1p(field("caption_words")),
    }
    x = center(np.stack(list(fields.values()), axis=-1))
    target = center(reference_mean)
    masks = np.arange(nc)[None, :] != np.arange(nc)[:, None]
    baseline = np.stack([x[i] @ fit(x[m], target[m]) for i, m in enumerate(masks)])
    raw = {
        "random": np.zeros_like(target),
        "shorter": -fields["length"],
        "specialist": x[:, :, 0],
        "codex": x[:, :, 1],
        "ensemble": baseline,
        "reference_oracle": reference_mean,
    }
    ceiling = (inp @ np.array([1, 2, 3])) / inp.sum(axis=2)
    raw["all_input"] = ceiling
    results = {k: [metric(v, actual)] for k, v in raw.items()}
    rng = np.random.default_rng(94265)
    for _ in range(DRAWS):
        draws = votes(inp, rng)
        labels = {str(k): draws[:, :, j] for j, k in enumerate(TAPS)}
        if cold is not None:
            initial = votes(cold, rng)
            labels["first"] = initial[:, :, 0]
            labels["first3"] = initial[:, :, 1]
            labels["first8"] = initial[:, :, 2]
        for kind, mean in labels.items():
            design = np.concatenate((x, center(mean)[:, :, None]), axis=-1)
            fusion = np.stack(
                [design[i] @ fit(design[m], target[m]) for i, m in enumerate(masks)]
            )
            for key, score in [
                ("fusion", fusion),
                ("vote", mean),
                ("vote_tie_model", mean + 1e-6 * baseline),
            ]:
                results.setdefault(key + "_" + kind, []).append(metric(score, actual))
        # Select four full other cartoons among the historical training group, 16 labels each.
        trainers = [
            rng.choice(np.flatnonzero(m), 64 // x.shape[1], replace=False)
            for m in masks
        ]
        train_labels = {
            "human": labels["1"],
            "human8": labels["8"],
            "specialist": x[:, :, 0],
            "codex": x[:, :, 1],
            "aggregate": ceiling,
        }
        if "first" in labels:
            train_labels["first"] = labels["first"]
        for kind, mean in train_labels.items():
            y = center(mean)
            pred = np.stack([x[i] @ fit(x[t], y[t]) for i, t in enumerate(trainers)])
            results.setdefault("transfer_" + kind, []).append(metric(pred, actual))
    meta = {
        "cartoons": nc,
        "captions": len(rows),
        "input_votes": int(inp.sum()),
        "reserve_votes": int(ref.sum()),
    }
    if cold is not None:
        meta["cold_votes"] = int(cold.sum())
        modes = ref == ref.max(axis=-1, keepdims=True)
        meta["negative_matches_mode"] = modes[:, :, 0].mean()
        meta["first_matches_mode"] = np.mean((modes * cold).sum(-1) / cold.sum(-1))
    return meta, {k: np.array(v).mean(axis=0) for k, v in results.items()}


def summarize(rows):
    meta, table = estimates(rows)
    n = meta["cartoons"]
    boot = np.random.default_rng(19862).multinomial(n, np.full(n, 1 / n), size=5000) / n
    out = {}
    for k, val in table.items():
        result = {
            "rating": float(val[:, 0].mean()),
            "funny_share": float(val[:, 1].mean()),
        }
        comps = ["ensemble", "specialist", "codex"]
        if k.startswith("transfer"):
            comps.extend(["transfer_codex", "transfer_specialist"])
        for m in comps:
            delta = val - table[m]
            result["vs_" + m] = {
                "rating_delta": delta[:, 0].mean(),
                "rating_ci95": np.quantile(boot @ delta[:, 0], [0.025, 0.975]).tolist(),
                "funny_delta": delta[:, 1].mean(),
                "funny_ci95": np.quantile(boot @ delta[:, 1], [0.025, 0.975]).tolist(),
            }
        out[k] = result
    return {"meta": meta, "results": out}
