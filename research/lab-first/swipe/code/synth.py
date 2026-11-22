"""Synthetic geometry and empirical residual controls, matched by intended word."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from wordfreq import top_n_list, zipf_frequency

from prepare import PAIRS, keyboard, normalize

OUT = Path("features")
SEED = 17702
REPLICATES = 8


def template(word, keys, rng=None):
    xy = np.asarray([keys[c] for c in word])
    length = np.linalg.norm(np.diff(xy, axis=0) * [2.5, 1], axis=1)
    duration = 0.3 + np.sqrt(length)
    if rng is not None:
        duration *= rng.lognormal(0, 0.20, len(duration))
        xy += rng.normal(size=xy.shape) * [0.018, 0.05]
        xy += rng.normal(size=2) * [0.012, 0.035]
    time = np.r_[0, np.cumsum(duration)]
    t = np.linspace(0, time[-1], 64)
    idx = np.minimum(len(word) - 2, np.searchsorted(time[1:], t))
    z = (t - time[idx]) / duration[idx]
    z = z**3 * (10 - 15 * z + 6 * z * z)
    pos = xy[idx] + z[:, None] * (xy[idx + 1] - xy[idx])
    sigma = 64 / (len(word) - 1) * (0.18 if rng is None else rng.uniform(0.09, 0.28))
    return gaussian_filter1d(pos.T, sigma, axis=1, mode="nearest").astype("float32")


def items(layout):
    buf = np.load(OUT / f"{layout}_data.npz")
    return json.loads(str(buf["items"])), buf["xy"]


def train_ids(rows):
    return np.array(
        [j for j, r in enumerate(rows) if not r["test_word"] and not r["test_user"]]
    )


def english_pool():
    rows, xy = items("qwerty")
    keys = keyboard("qwerty")
    ids = train_ids(rows)
    guides = np.stack([template(rows[j]["word"], keys) for j in ids])
    return guides, xy[ids] - guides


def build_vocab(layout, rows, lang):
    keys = keyboard(layout)
    freq = {}
    for token in top_n_list(lang, 20000):
        word = normalize(token, keys)
        if not word:
            continue
        freq[word] = max(freq.get(word, 0), zipf_frequency(token, lang))
    for word in {r["word"] for r in rows}:
        freq.setdefault(word, zipf_frequency(word, lang))
    vocab = sorted(freq)
    index = {w: i for i, w in enumerate(vocab)}
    (OUT / f"{layout}_vocab.json").write_text(json.dumps({w: freq[w] for w in vocab}))
    return index


def prepare(layout, guides, residuals):
    keys = keyboard(layout)
    rows, xy = items(layout)
    index = build_vocab(layout, rows, PAIRS[layout])
    rng = np.random.default_rng(SEED)
    if layout == "qwerty":
        human = rng.choice(train_ids(rows), 1024, replace=False)
        collect = {"reference": (human, xy[human])}
    else:
        test = np.array(
            [j for j, r in enumerate(rows) if r["test_user"] and r["test_word"]]
        )
        if layout == "russian_extra":
            ideal = np.stack([template(rows[i]["word"], keys) for i in test])
            for source, paths in [("test", xy[test]), ("ideal", ideal)]:
                np.savez_compressed(
                    OUT / f"{layout}_{source}.npz",
                    ids=test,
                    xy=paths,
                    label=[index[rows[i]["word"]] for i in test],
                )
            return
        byword = {}
        for i in train_ids(rows):
            byword.setdefault(rows[i]["word"], []).append(i)
        prompts = rng.choice(sorted(byword), 192, replace=False)
        human = np.array([rng.choice(byword[w]) for w in prompts])
        assert set(prompts).isdisjoint(rows[i]["word"] for i in test)
        if rows[0]["session"] is not None:
            assert {rows[j]["session"] for j in human}.isdisjoint(
                rows[i]["session"] for i in test
            )
        observed = np.stack([template(w, keys) for w in prompts])
        scale = np.array([2.5, 1])[None, :, None]
        cost = cdist(
            (observed * scale).reshape(len(prompts), -1),
            (guides * scale).reshape(len(guides), -1),
            "sqeuclidean",
        )
        nearby = np.argsort(cost, axis=1)[:, :REPLICATES]
        transfer = (observed[:, None] + residuals[nearby]).reshape(-1, 2, 64)
        generated = np.stack(
            [template(w, keys, rng) for w in prompts for _ in range(REPLICATES)]
        )
        copies = np.repeat(human, REPLICATES)
        collect = {
            "human": (human, xy[human]),
            "test": (test, xy[test]),
            "geometry": (copies, generated),
            "residual": (copies, transfer),
        }
        ideal = np.stack([template(rows[i]["word"], keys) for i in test])
        collect["ideal"] = (test, ideal)
        first = np.array([i for i, r in enumerate(rows) if r["first"]])
        if len(first):
            collect["first"] = (first, xy[first])
    for name, (ids, traces) in collect.items():
        np.savez_compressed(
            OUT / f"{layout}_{name}.npz",
            ids=ids,
            xy=traces,
            label=[index[rows[i]["word"]] for i in ids],
        )


if __name__ == "__main__":
    examples = english_pool()
    for layout in PAIRS:
        prepare(layout, *examples)
