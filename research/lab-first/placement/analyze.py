"""Evaluate frozen placement selectors and equal-budget calibrators against OPA votes."""

import json
import sys

import numpy as np

from sample import ROOT, load


def read(name):
    return [json.loads(s) for s in (ROOT / name).read_text().splitlines()]


def source(split):
    examples = load(split)
    q = {tuple(r["items"]): r for r in read(f"{split}_qwen.jsonl")}
    spec = {r["id"]: r for r in read(f"{split}_specialist.jsonl")}
    choices = []
    for pair in examples:
        first = pair[0]
        result = q[tuple(r["id"] for r in pair)]
        opts = []
        for r, raw in zip(pair, result["binary"], strict=True):
            info = spec[r["id"]].copy()
            width, height = info.pop("size")
            del info["id"]
            x, y, w, h = r["box"]
            horizontal = (x + w / 2) / width
            vertical = (y + h / 2) / height
            info.update(
                lower=vertical,
                horizontal=horizontal,
                center=-np.hypot(horizontal - 0.5, vertical - 0.5),
                bottom_center=-np.hypot(horizontal - 0.5, vertical - 0.8),
                binary=raw[0] - raw[1],
                label=r["label"] - 0.5,
            )
            info["binary_tanh"] = np.tanh(info["binary"] / 4)
            info["sopa_tanh"] = np.tanh(info["sopa_raw"] / 4)
            opts.append(info)
        score = opts[0]
        if len(pair) == 2:
            score = {k: v - opts[1][k] for k, v in score.items()}
            f, b = result["paired"]
            score["first"] = f[0] - f[1]
            score["reverse"] = b[1] - b[0]
            score["paired"] = (score["first"] + score["reverse"]) / 2
        score.update(bg=first["bg"], fg=first["fg"], cat=first["cat"])
        choices.append(score)
    return {k: np.array([t[k] for t in choices]) for k in choices[0]}


def correct(val, target):
    return (np.sign(val) * np.sign(target) + 1) / 2


def resample(data, draws=5000):
    rng = np.random.default_rng(543012)
    counts = []
    for group in (data["bg"], data["fg"]):
        ids, idx = np.unique(group, return_inverse=True)
        n = len(ids)
        counts.append(rng.multinomial(n, np.full(n, 1 / n), size=draws)[:, idx])
    weights = counts[0] * counts[1]
    return [x / x.sum(1, keepdims=True) for x in (counts[0], weights)]


def report(data, losses, comparisons):
    bg = data["bg"]
    bgs, n = np.unique(bg, return_inverse=True)
    weights = resample(data)
    info = {}
    for name, v in losses.items():
        info[name] = {
            "credit": float(v.sum()),
            "accuracy": float(v.mean()),
            "background_mean": float(
                (np.bincount(n, weights=v) / np.bincount(n)).mean()
            ),
        }
    effects = {}
    for a, b in comparisons:
        change = losses[a] - losses[b]
        effects[a + " minus " + b] = {
            "difference": float(change.mean()),
            "bg95": np.quantile(weights[0] @ change, [0.025, 0.975]).tolist(),
            "bg_fg95": np.quantile(weights[1] @ change, [0.025, 0.975]).tolist(),
        }
    return {
        "count": len(bg),
        "scenes": len(bgs),
        "cutouts": len(set(data["fg"])),
        "results": info,
        "difference": effects,
    }


def frozen(split):
    d = source(split)
    vals = {
        k: correct(v, d["label"])
        for k, v in d.items()
        if k not in ("fg", "bg", "cat", "label", "binary_tanh", "sopa_tanh")
    }
    cmp = [
        ("sopa_raw", "lower"),
        ("sopa_raw", "paired"),
        ("opa_crop", "ho_crop"),
        ("opa_stretch", "ho_stretch"),
        ("paired", "ho_crop"),
        ("paired", "sim"),
        ("paired", "binary"),
        ("paired", "lower"),
        ("paired", "bottom_center"),
        ("sim", "ho_crop"),
    ]
    if split == "test":
        gemma = {g["id"]: g["response"].strip().upper() for g in read("gemma.jsonl")}
        keys = [p[0]["id"] for p in load(split)]
        if len(gemma) == len(keys):
            values = np.array([{"A": 1, "B": -1}.get(gemma[i], 0) for i in keys])
            vals["gemma"] = correct(values, d["label"])
            cmp.extend([("gemma", "sopa_raw"), ("gemma", "lower"), ("gemma", "paired")])
    result = report(d, vals, cmp)
    result["lower_wrong"] = {
        k: float(v[vals["lower"] == 0].sum()) for k, v in vals.items()
    }
    result["correct_tied_wrong"] = {
        k: [int((v == m).sum()) for m in (1, 0.5, 0)] for k, v in vals.items()
    }
    result["same_selection_reversed"] = int(
        sum(np.sign(d["first"]) == np.sign(d["reverse"]))
    )
    for group in ["cat", "bg"]:
        result["by_" + group] = {
            key: {
                "n": int((d[group] == key).sum()),
                **{
                    k: float(vals[k][d[group] == key].sum())
                    for k in [
                        "paired",
                        "binary",
                        "sim",
                        "sopa_raw",
                        "ho_crop",
                        "opa_crop",
                        "lower",
                        "bottom_center",
                    ]
                },
            }
            for key in np.unique(d[group])
        }
    return result


def save(name, value):
    fn = ROOT / name
    if "--check" in sys.argv:

        def eq(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a:
                    eq(a[k], b[k])
            elif isinstance(a, str):
                assert a == b
            else:
                np.testing.assert_allclose(a, b, atol=1e-7)

        eq(value, json.loads(fn.read_text()))
    else:
        fn.write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    r = frozen("test")
    print(r["correct_tied_wrong"])
    save("frozen.json", r)
