"""Paired one-observer search-time prediction with disjoint stimuli and people."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

KEY = ["img_name", "tgt_id", "cue"]


def fold(value, k):
    return int(hashlib.sha256(value.encode()).hexdigest(), 16) % k


def data():
    t = pd.read_csv("trials.csv")
    t["person_fold"] = t.pid.map(lambda x: fold(x, 2))
    t["image_fold"] = t.img_name.map(lambda x: fold(x, 3))
    t["log"] = np.log(t.TIME)
    t["fast"] = (t.TIME <= 2.4).astype(float)
    # Pair every available observer with each independent donor from the same half.
    donor = t[[*KEY, "person_fold", "pid", "log"]].rename(
        columns={"pid": "donor", "log": "peer"}
    )
    d = t.merge(donor, on=[*KEY, "person_fold"])
    others = d[d.pid != d.donor]
    # Singletons augment the fitted automatic models; no fabricated peer values.
    singles = t.merge(
        others[[*KEY, "pid"]].drop_duplicates(),
        on=[*KEY, "pid"],
        how="left",
        indicator=True,
    )
    singles = singles.loc[singles._merge == "left_only"].drop(columns="_merge")
    d = pd.concat([others, singles], ignore_index=True)
    d["w"] = 1 / d.groupby(KEY + ["pid"]).pid.transform("size")
    d["task_w"] = 1 / d[d.peer.notna()].groupby(KEY).pid.transform("size")
    f = pd.read_csv("features.csv")
    x = pd.get_dummies(
        d.merge(f, on=KEY[:2], how="left", validate="many_to_one")[
            [*f.columns[2:], "cue", "category"]
        ],
        dtype=float,
    )
    assert x.cx.notna().all()
    return d, x


def timing_model(features, labels, weights):
    model = CatBoostRegressor(
        iterations=220,
        depth=5,
        learning_rate=0.065,
        l2_leaf_reg=5,
        loss_function="MultiRMSE",
        random_seed=181,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(features, labels, sample_weight=weights)
    return model


def fit(d, x, group):
    out = d.copy()
    rng = np.random.default_rng(334)
    for domain in sorted(d[group].unique()):
        for half in (0, 1):
            train = (d[group] != domain) & (d.person_fold != half)
            test = (d[group] == domain) & (d.person_fold == half)
            assert not set(d.loc[train, "pid"]) & set(d.loc[test, "pid"])
            assert not set(d.loc[train, "img_name"]) & set(d.loc[test, "img_name"])
            shuffled = d.peer.copy()
            for _, s in d[d.peer.notna()].groupby([group, "cue", "donor"]):
                shuffled.loc[s.index] = rng.permutation(s.peer)
            for method, features in [
                ("auto", x),
                ("human", x.assign(peer=d.peer)),
                ("sham", x.assign(peer=shuffled)),
            ]:
                # Joint squared loss on log seconds and binary completion.
                model = timing_model(
                    features[train], d.loc[train, ["log", "fast"]], d.loc[train, "w"]
                )
                est = model.predict(features[test], thread_count=3)
                out.loc[test, method] = est[:, 0]
                out.loc[test, method + "_p"] = np.clip(est[:, 1], 0, 1)
    return out


def scores(d, method):
    return pd.DataFrame(
        {
            "seconds": abs(d.TIME - np.exp(d[method])),
            "log_abs": abs(d["log"] - d[method]),
            "brier": (d.fast - d[method + "_p"]) ** 2,
        }
    )


def summary(d, methods):
    res = {}
    for metric in methods:
        metrics = scores(d, metric)
        res[metric] = dict(
            zip(metrics, np.average(metrics, weights=d.task_w, axis=0), strict=True)
        )
    return res


def interval(d, method1="auto", method2="human", n=2000):
    # Resample screenshots and individuals independently, tying donor/recipient
    # multiplicities to the same participant draw. Conditional on fitted models.
    rng = np.random.default_rng(223)
    screens, im = np.unique(d.img_name, return_inverse=True)
    people = np.unique(np.r_[d.pid, d.donor])
    a = np.searchsorted(people, d.pid)
    b = np.searchsorted(people, d.donor)
    delta = scores(d, method1) - scores(d, method2)
    values = delta.to_numpy()
    base = d.task_w.to_numpy()
    draws = []
    for _ in range(n):
        si = np.bincount(
            rng.integers(len(screens), size=len(screens)), minlength=len(screens)
        )
        sp = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        w = base * si[im] * sp[a] * sp[b]
        if w.sum():
            draws.append(w @ values / w.sum())
    return dict(
        zip(delta, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(), strict=True)
    )


def report(out, name, methods):
    d = out[out.peer.notna()].copy()
    d["peer_p"] = (np.exp(d.peer) <= 2.4).astype(float)
    assert (d.pid != d.donor).all()
    res = {
        "pairs": len(d),
        "tasks": len(d[KEY].drop_duplicates()),
        "screens": d.img_name.nunique(),
        "people": d.pid.nunique(),
        "all": summary(d, methods),
        "ci_improvement": interval(d),
    }
    for col in ["category", "cue"]:
        res[col] = {k: summary(sub, methods) for k, sub in d.groupby(col)}
    Path(name + ".json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        name, {k: v for k, v in res.items() if k not in ("category", "cue")}, flush=True
    )


if __name__ == "__main__":
    d, x = data()
    for group in ["category", "image_fold"]:
        out = fit(d, x, group)
        out.to_csv(group + ".csv", index=False)
        report(out, group, ["auto", "human", "sham", "peer"])
