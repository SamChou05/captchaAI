"""Aggregate evaluated songs and timing without music or identities."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import K


def bootstrap(blocks):
    keys, i = np.unique(blocks, return_inverse=True)
    n = len(keys)
    rng = np.random.default_rng(11476)
    count = rng.multinomial(n, np.full(n, 1 / n), size=5000)[:, i]
    return count / count.sum(axis=1, keepdims=True)


def model_summaries(path):
    d = dict(np.load(path))
    n = len(d["stem"])
    low = np.argsort(d["agreement"], kind="stable")[: (n + 3) // 4]
    octave = np.abs(np.log2(d["periods"][:, 0] / d["periods"][:, 1]))
    half = np.flatnonzero(np.abs(octave - 1) < np.log2(1.08))
    arms = [
        k for k in d if k not in ("country", "fold", "periods", "agreement", "stem")
    ]
    out = {}
    for name, idx in [
        ("all", np.arange(n)),
        ("low_agreement", low),
        ("half_double", half),
    ]:
        w = bootstrap(idx)
        c = bootstrap(d["country"][idx])
        results = {}
        for k in arms:
            score = d[k][idx]
            delta = score - d["auto"][idx]
            results[k] = {
                "mean": score.mean(0).tolist(),
                "delta": delta.mean(0).tolist(),
                "song_ci": np.quantile(w @ delta, [0.025, 0.975], axis=0).T.tolist(),
                "country_ci": np.quantile(c @ delta, [0.025, 0.975], axis=0).T.tolist(),
            }
        out[name] = {"n": len(idx), "scores": results}
    return out


def tempo(x, y):
    errors = np.abs(np.log2(x / y))
    ok = errors <= np.log2(1.08)
    return np.stack([ok, ok | (np.abs(errors - 1) <= np.log2(1.08))], axis=-1)


def timing(path):
    d = np.load(path)
    labels = [a + str(k) for a in ("cold", "warm") for k in K]
    elapsed = d["elapsed"]
    true = d["reference_period"]
    valid = np.isfinite(true) & (true > 0)
    out = {"later_usable": int(valid.sum()), "trials": len(valid)}
    for j, key in enumerate(labels):
        t = elapsed[:, j]
        out[key] = {
            "elapsed_q25_q50_q75": np.quantile(t, [0.25, 0.5, 0.75]).tolist(),
            "before_3": float(np.mean(t < 3)),
            "before_5": float(np.mean(t < 5)),
        }
    candidates = np.column_stack([d["estimates"], d["auto_period"]])
    labels += ["madmom", "beat_this"]
    elapsed = np.column_stack([elapsed, np.zeros((len(elapsed), 2))])
    by_song = []
    for s in np.unique(d["stem"]):
        ids = np.flatnonzero((d["stem"] == s) & valid)
        delta = tempo(candidates[ids, None, :], true[ids][None, :, None])
        own = delta[np.arange(len(ids)), np.arange(len(ids))]
        independent = (delta.sum(axis=1) - own) / (len(ids) - 1)
        by_song.append((own, independent, elapsed[ids], np.isfinite(candidates[ids])))
    for j, name in enumerate(labels):
        if name.endswith("1"):
            continue
        entry = out.setdefault(name, {})
        for deadline in (3, 5):
            values = []
            counts = []
            for own, ind, t, finite in by_song:
                ok = (t[:, j] < deadline) & finite[:, j]
                vals = np.column_stack([own[:, j], ind[:, j]])
                values.append((vals * ok[:, None]).mean(axis=0))
                counts.append(ok.mean())
            allrate = np.mean(values, 0)
            entry[f"tempo_by_{deadline}"] = allrate.tolist()
            entry[f"tempo_given_{deadline}"] = (allrate / np.mean(counts)).tolist()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=Path("."))
    folder = ap.parse_args().folder
    print(
        json.dumps(
            {
                "timing": timing(folder / "clocks.npz"),
                "native": model_summaries(folder / "scores2.npz"),
                "expanded": model_summaries(folder / "scores10.npz"),
            },
            indent=2,
        )
    )
