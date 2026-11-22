"""Estimate human swipe duration from the word and layout before seeing any motion."""

import contextlib
import io
import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from wordfreq import zipf_frequency

import prepare
from prepare import keyboard
from synth import train_ids

LAYOUTS = ["german", "azerty", "spanish", "dvorak", "clearflow"]
ROOT = Path("durations")


@cache
def coordinates(layout):
    return keyboard(layout)


@cache
def features(layout, word):
    keys = coordinates(layout)
    xy = np.array([keys[c] for c in word]) * np.array([2.5, 1.0])
    shift = np.diff(xy, axis=0)
    leg = np.linalg.norm(shift, axis=1)
    units = shift / np.maximum(leg, 1e-10)[:, None]
    turns = (units[:-1] * units[1:]).sum(axis=1)
    return [
        len(word),
        len(set(word)),
        np.sum(leg < 1e-8),
        leg.sum(),
        np.sqrt(leg).sum(),
        leg.max(),
        np.linalg.norm(xy[-1] - xy[0]),
        np.abs(shift[:, 0]).sum(),
        np.abs(shift[:, 1]).sum(),
        np.sum(turns < 0),
        np.sum(turns < -0.8),
        np.sum(turns > 0.8),
        zipf_frequency(word, prepare.PAIRS[layout]),
    ]


def group(layout):
    buf = np.load(ROOT / f"{layout}_data.npz")
    rows = json.loads(str(buf["items"]))
    x = np.asarray([features(layout, r["word"]) for r in rows])
    y = np.asarray([np.log(r["ms"]) for r in rows])
    return rows, x, y


def baseline():
    rows, x, y = group("qwerty")
    train = train_ids(rows)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=10,
        early_stopping=False,
    )
    model.fit(x[train], y[train])
    scale = StandardScaler().fit(x[train])
    return scale, model, scale.transform(x[train]), y[train] - model.predict(x[train])


def fit(layout, scale, model, en, resid):
    rows, raw, y = group(layout)
    default = model.predict(raw)
    x = scale.transform(raw)
    train = train_ids(rows)
    test = np.array(
        [i for i, r in enumerate(rows) if r["test_word"] and r["test_user"]]
    )
    xtr = x[train]
    diff = y[train] - default[train]
    dist = cdist(xtr, en, "sqeuclidean")
    neighbors = np.argsort(dist, axis=1)[:, :8]
    similar = np.median(resid[neighbors], axis=1)
    rng = np.random.default_rng(63841)
    info = {
        "layout": layout,
        "train_rows": len(train),
        "train_sessions": len({rows[i]["session"] for i in train}),
        "test_rows": len(test),
        "test_sessions": len({rows[i]["session"] for i in test}),
        "observed_median": float(np.median(np.exp(y[test]))),
        "english_predictor_median": float(np.median(np.exp(default[test]))),
    }
    predictions = {"english": default[test][None]}
    for _ in range(100):
        chosen = rng.choice(len(train), 64, replace=False)
        for source, signal in [("human", diff), ("similar", similar)]:
            median = np.median(signal[chosen])
            predictions.setdefault(source + "_median", []).append(
                default[test] + median
            )
            # Restrict extreme duration influence without dropping test examples.
            target = np.clip(signal[chosen], -1.5, 1.5)
            correction = Ridge(alpha=64).fit(xtr[chosen], target)
            predictions.setdefault(source + "_ridge", []).append(
                default[test] + correction.predict(x[test])
            )
    groups = np.unique([rows[j]["session"] for j in test], return_inverse=True)[1]
    result = {"meta": json.dumps(info), "groups": groups}
    for name, preds in predictions.items():
        log = np.asarray(preds)
        result[name] = np.stack(
            (np.abs(np.exp(log) - np.exp(y[test])), np.abs(log - y[test])), axis=-1
        ).mean(axis=0)
    np.savez_compressed(ROOT / f"{layout}_timing.npz", **result)
    print(
        layout,
        info["test_rows"],
        info["test_sessions"],
        [(k, round(result[k][:, 0].mean())) for k in predictions],
        flush=True,
    )


if __name__ == "__main__":
    prepare.PAIRS.update({"clearflow": "en", "dvorak": "en"})
    with contextlib.redirect_stdout(io.StringIO()):
        prepare.read(ROOT)
    ref = baseline()
    for name in LAYOUTS:
        fit(name, *ref)
