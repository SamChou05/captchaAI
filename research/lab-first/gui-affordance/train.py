"""Train hierarchy and frozen visual predictors on the original train apps."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
VIS = ROOT / "visual"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(row):
    return row["img_id"] + "_" + row["object_id"]


def textual(s):
    s = re.sub("([a-z])([A-Z])", r"\1 \2", s)
    return re.findall("[a-z]+", s.lower())


def tabular(row):
    columns = (
        "clickable",
        "long_clickable",
        "focusable",
        "enabled",
        "selected",
        "visible_to_user",
        "scrollable_horizontal",
        "scrollable_vertical",
        "checked",
        "checkable",
        "depth",
        "child_count",
        "sibling_count",
        "parent_clickable",
        "ancestor_clickable",
        "ancestor_scrollable",
        "descendant_clickable",
    )
    d = {c: float(row[c]) if row[c] is not None else -1.0 for c in columns}
    x, y, r, b = np.array(row["bounds"]) / np.tile(
        [row["frame_width"], row["frame_height"]], 2
    )
    d.update(
        x=x,
        y=y,
        r=r,
        b=b,
        cx=(x + r) / 2,
        cy=(y + b) / 2,
        width=r - x,
        height=b - y,
        area=(r - x) * (b - y),
        aspect=(r - x) / max(b - y, 0.001),
    )
    for kind in ("class", "parent_class"):
        d[kind] = (row[kind] or "").split(".")[-1]
    for kind in ("text", "content_desc", "resource_id"):
        s = (
            (row[kind] or "").split("/")[-1]
            if kind == "resource_id"
            else row[kind] or ""
        )
        if not isinstance(s, str):
            s = str(s)
        d[kind + "_length"] = len(s)
        d[kind + "_upper"] = int(s.isupper())
        d[kind + "_digits"] = sum(c.isdigit() for c in s)
        words = textual(s)
        d[kind + "_words"] = len(words)
        d[kind + "_first"] = words[0] if words else ""
        d[kind + "_last"] = words[-1] if words else ""
    return d


def features(rows, train):
    records = [tabular(r) for r in rows]
    cols, cats = [], []
    for k in records[0]:
        a = np.array([r[k] for r in records])
        cat = a.dtype.kind == "U"
        if cat:
            freq = Counter(a[train])
            values = {v: j for j, (v, n) in enumerate(freq.most_common(96)) if n >= 8}
            a = np.array([values.get(v, 100) for v in a])
        cats.append(cat)
        cols.append(a)
    return np.stack(cols, axis=1), cats


def hierarchy(train, y, rows):
    x, cats = features(rows, train)
    model = HistGradientBoostingRegressor(
        categorical_features=cats,
        max_iter=185,
        l2_regularization=5,
        max_leaf_nodes=20,
        learning_rate=0.07,
        early_stopping=False,
        random_state=46,
    )
    model.fit(x[train], y[train])
    return model.predict(x)


def scaled(raw, train):
    raw = raw.astype(np.float32)
    mu = raw[train].mean(0)
    s = raw[train].std(0)
    return normalize((raw - mu) / np.maximum(s, np.percentile(s, 10)))


def kernel(x, train, y):
    x = scaled(x, train)
    ids = np.random.default_rng(3253).permutation(np.flatnonzero(train))[:1500]
    k = np.exp(-0.65 * euclidean_distances(x, x[ids], squared=True)).astype(np.float64)
    # Nyström kernel ridge. Normal equations in the span of sampled landmarks.
    a = k[train]
    center = y[train].mean()
    w = solve(
        a.T @ a + 0.4 * k[ids] + 0.003 * np.eye(len(ids)),
        a.T @ (y[train] - center),
        assume_a="pos",
    )
    return k @ w + center


def train_part(part):
    rows = read(ROOT / "data/manifest.jsonl")
    train = np.array([r["split"] == "train" for r in rows])
    reserve = {r["key"] for r in read(VIS / "blind_key.jsonl")}
    train &= np.array([key(r) not in reserve for r in rows])
    y = np.array([r["raters_marked_tappable"] for r in rows]) / 5
    keys = np.array([key(r) for r in rows])
    saved = {"keys": keys}
    if part == "hierarchy":
        saved["hierarchy"] = hierarchy(train, y, rows)
        src = [
            {
                k: r[k]
                for k in (
                    "img_id",
                    "object_id",
                    "split",
                    "app",
                    "activity_package",
                    "clickable",
                    "ancestor_clickable",
                    "descendant_clickable",
                    "enabled",
                    "raters_marked_tappable",
                )
            }
            for r in rows
        ]
        (ROOT / "items.jsonl").write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in src)
        )
    else:
        f = CACHE / "dino.npz" if part == "dino" else VIS / "features.npz"
        with np.load(f) as z:
            x = z["features"]
            present = z["keys"]
        idx = {k: i for i, k in enumerate(keys)}
        ix = np.array([idx[k] for k in present])
        if part == "qwen":
            q = {r["key"]: r["qwen_p"] for r in read(VIS / "qwen.jsonl")}
            saved["qwen_raw"] = np.array([q.get(k, np.nan) for k in keys])
        assert train[ix].sum() >= 100
        probs = kernel(x, train[ix], y[ix])
        saved[part] = np.full(len(keys), np.nan)
        saved[part][ix] = probs
    np.savez_compressed(ROOT / (part + ".npz"), **saved)
    print(part, {k: int(np.isfinite(v).sum()) for k, v in saved.items() if k != "keys"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["hierarchy", "dino", "qwen"])
    train_part(p.parse_args().part)
