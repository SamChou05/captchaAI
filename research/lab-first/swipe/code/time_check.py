"""Stress-test ergonomic estimates with other layouts and held-out canvas size groups."""

import contextlib
import io
import json
from collections import Counter
from functools import cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import prepare
from synth import train_ids
from time_study import LAYOUTS, ROOT, baseline, coordinates, group


@cache
def load(layout):
    rows, x, y = group(layout)
    keys = coordinates(layout)
    common = coordinates("qwerty")
    locations = {
        k: np.linalg.norm((np.asarray(v) - common[k]) * [2.5, 1.0])
        if k in common
        else 1.0
        for k, v in keys.items()
    }
    move = np.mean(list(locations.values()))
    extras = np.array(
        [
            [
                sum(locations[c] for c in r["word"]),
                sum(locations[c] > 0.3 for c in r["word"]),
                move,
                move * len(r["word"]),
            ]
            for r in rows
        ]
    )
    return rows, np.column_stack([x, extras]), y


def train_prior(target, exclude):
    inputs = []
    durations = []
    weights = []
    for language in ["qwerty", *LAYOUTS]:
        if language == target:
            continue
        rows, x, y = load(language)
        sub = np.array(
            [i for i in train_ids(rows) if rows[i]["session"] not in exclude]
        )
        inputs.append(x[sub])
        durations.append(y[sub])
        weights.extend(np.full(len(sub), 1000 / len(sub)))
    x = np.concatenate(inputs)
    y = np.concatenate(durations)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=10,
        early_stopping=False,
    )
    model.fit(x, y, sample_weight=np.array(weights))
    scale = StandardScaler().fit(x)
    return model, scale


def study(layout, mode, en_scale, english_model):
    rows, x, y = load(layout)
    canvas = [r["canvas"] for r in rows]
    popular, n = Counter(canvas).most_common(1)[0]
    major = np.array(canvas) == popular
    if mode == "session":
        train = train_ids(rows)
        test = np.array(
            [i for i, r in enumerate(rows) if r["test_word"] and r["test_user"]]
        )
    else:
        test = np.array(
            [i for i, r in enumerate(rows) if r["test_word"] and not major[i]]
        )
        block = {rows[i]["session"] for i in test}
        train = np.array(
            [
                i
                for i, r in enumerate(rows)
                if not r["test_word"] and major[i] and r["session"] not in block
            ]
        )
    info = {
        "layout": layout,
        "modal_share": n / len(rows),
        "train_rows": len(train),
        "train_sessions": len({rows[i]["session"] for i in train}),
        "test_rows": len(test),
        "test_sessions": len({rows[i]["session"] for i in test}),
    }
    if len(train) < 64 or len(test) == 0:
        print(layout, "skipped", info)
        return
    info["train_median"] = float(np.median(np.exp(y[train])))
    info["test_median"] = float(np.median(np.exp(y[test])))
    base, scale = train_prior(layout, {r["session"] for r in rows})
    prior = base.predict(x)
    z = scale.transform(x)
    length = x[:, :1]
    delta = y - prior
    groups = np.unique([rows[i]["session"] for i in test], return_inverse=True)[1]
    results = {"groups": groups}
    base_en = english_model.predict(x[:, :-4])
    en_delta = y - base_en
    preds = {"pooled": prior[test][None], "english": base_en[test][None]}
    rng = np.random.default_rng(63841)
    early = train[[rows[i]["first"] for i in train]]
    if layout == "clearflow":
        held_sessions = {r["session"] for r in rows}
        offsets = {}
        for source in ["kasroz", *LAYOUTS]:
            if source == layout:
                continue
            candidates, other_x, other_y = load(source)
            select = np.array(
                [
                    i
                    for i, r in enumerate(candidates)
                    if not r["test_word"] and r["session"] not in held_sessions
                ]
            )
            if len(select):
                errors = other_y[select] - english_model.predict(other_x[select, :-4])
                offsets[source] = float(np.median(errors))
        info["log_offsets"] = offsets
        preds["generic_shift"] = (base_en[test] + np.median(list(offsets.values())))[
            None
        ]
        preds["kasroz_shift"] = (base_en[test] + offsets["kasroz"])[None]
        accepted = set(json.loads((ROOT / "accepted.json").read_text()))
        recognized = np.array([j for j in early if rows[j]["id"] in accepted])
        info["early"] = len(early)
        info["early_correct"] = len(recognized)
        eligible_rng = np.random.default_rng(8822)
    separate = np.random.default_rng(8822)
    for _ in range(100):
        if layout == "clearflow" and len(early) >= 8:
            if len(recognized) >= 8:
                ids_ok = eligible_rng.choice(recognized, 8, replace=False)
                preds.setdefault("eight_accepted", []).append(
                    base_en[test] + np.median(en_delta[ids_ok])
                )
            sample = separate.choice(early, 8, replace=False)
            preds.setdefault("eight_first", []).append(
                base_en[test] + np.median(en_delta[sample])
            )
        ids = rng.choice(train, 64, replace=False)
        for budget in (1, 4, 16, 64):
            pick = ids[:budget]
            off = np.median(delta[pick])
            preds.setdefault("offset" + str(budget), []).append(prior[test] + off)
        model = Ridge(alpha=64).fit(z[ids], np.clip(delta[ids], -1.5, 1.5))
        preds.setdefault("pooled_ridge", []).append(
            prior[test] + model.predict(z[test])
        )
        preds.setdefault("english_offset", []).append(
            base_en[test] + np.median(en_delta[ids])
        )
        fe = Ridge(alpha=64).fit(
            x[ids, :-4] / en_scale.scale_, np.clip(en_delta[ids], -1.5, 1.5)
        )
        preds.setdefault("english_ridge", []).append(
            base_en[test] + fe.predict(x[test, :-4] / en_scale.scale_)
        )
        fit = Ridge(alpha=1).fit(np.log(length[ids]), y[ids])
        preds.setdefault("length", []).append(fit.predict(np.log(length[test])))
    for name, p in preds.items():
        log = np.asarray(p)
        results[name] = np.stack(
            (np.abs(np.exp(log) - np.exp(y[test])), np.abs(log - y[test])), axis=-1
        ).mean(axis=0)
    print(
        layout,
        mode,
        len(test),
        len(set(groups)),
        [(k, int(results[k][:, 0].mean())) for k in preds],
        flush=True,
    )
    results["meta"] = json.dumps(info)
    np.savez_compressed(ROOT / f"{layout}_{mode}.npz", **results)


if __name__ == "__main__":
    prepare.PAIRS.update({"clearflow": "en", "dvorak": "en", "kasroz": "en"})
    with contextlib.redirect_stdout(io.StringIO()):
        prepare.read(ROOT)
    en_scale, english_model, _, _ = baseline()
    for layout in LAYOUTS:
        for mode in ("session", "canvas"):
            study(layout, mode, en_scale, english_model)
