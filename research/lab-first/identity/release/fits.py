"""Predict how people would rate novel variants, withholding entire product lines."""

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import fileid
from prior import features, predict

FAMILIES = (
    "GPT Image",
    "Nano Banana",
    "Ideogram",
    "MAI-Image",
    "Qwen-Image",
    "Seedream",
    "Kling Image",
)


def family(names):
    out = np.full(names.shape, -1, dtype=int)
    for i, name in enumerate(FAMILIES):
        out[np.char.startswith(names, name)] = i
    return out


def load():
    d = dict(np.load(ROOT / "inputs.npz"))
    base = dict(np.load(ROOT.parent / "inputs.npz"))
    lookup = dict(zip(base["feature_codes"], base["x"]))
    assert not set(d["codes"]) & set(lookup)
    lookup.update(zip(d["codes"], d["x"]))
    names = d["editors"][d["model"]]
    photos = d["photos"][d["photo"]]
    idx = np.isin(photos, base["photos"])
    assert len(np.unique(photos[idx])) == 117
    order = names[:, 0] < names[:, 1]
    d["model"] = np.sort(d["model"], axis=1)
    d["votes"][~order] = d["votes"][~order][:, ::-1]
    g = family(d["editors"])
    groups = g[d["model"]]
    d["groups"] = groups
    d["train"] = idx
    d["same"] = (groups[:, 0] == groups[:, 1]) & (groups[:, 0] != -1)
    d["q"] = d["votes"][:, 0] / d["votes"].sum(1)
    empty = np.full(len(base["names"]), np.nan)
    x = {"names": base["names"], "models": d["model"]}
    for j, k in enumerate("ab"):
        x[k] = np.stack(
            [
                lookup.get(fileid(p, m), empty)
                for p, m in zip(photos, d["editors"][d["model"][:, j]])
            ]
        )
    available = np.isfinite(x["a"]).all(1) & np.isfinite(x["b"]).all(1)
    assert np.array_equal(available, idx)
    raw, sets = features(x)
    d["compact"] = sets["compact"]
    d["full"] = sets["full"]
    d["blend"] = np.column_stack((raw["sface"], raw["dino_patch_center"]))
    return d


def train(d):
    policy_names = [
        "blend",
        "cal_blend",
        "compact",
        "full",
        "boost_compact",
        "boost_full",
    ]
    groups = d["groups"]
    ready = d["train"]
    families = np.unique(groups[d["same"], 0])
    record = {}
    for r in (1, 2):
        for omit in itertools.combinations(families, r):
            tr = ready & ~np.isin(groups, omit).any(1)
            target = ready & d["same"] & np.isin(groups[:, 0], omit)
            predictors = {}
            blend = (d["blend"] / np.std(d["blend"][tr], axis=0)).sum(1)
            predictors["blend"] = 0.5 + 0.5 * np.sign(blend[target])
            predictors["cal_blend"] = predict(
                blend[tr, None], d["q"][tr], blend[target, None], "ridge"
            )
            for typ in policy_names[2:]:
                feat = d[typ.removeprefix("boost_")]
                predictors[typ] = predict(feat[tr], d["q"][tr], feat[target], typ)
            prefix = "_".join(map(str, omit))
            record[prefix] = np.stack([predictors[n] for n in policy_names], axis=-1)
            record[prefix + "ids"] = np.flatnonzero(target)

    record["names"] = policy_names
    return record


def dino_only(d, base):
    val = {}
    for key, arr in base.items():
        if key == "names":
            continue
        if key.endswith("ids"):
            val[key] = arr
            continue
        omit = list(map(int, key.split("_")))
        held = base[key + "ids"]
        hist = d["train"] & ~np.isin(d["groups"], omit).any(1)
        x = d["blend"][:, 1]  # dino
        y = d["q"] - 0.5
        b = np.dot(x[hist], y[hist]) / np.dot(x[hist], x[hist])
        assert b > 0
        z = 0.5 + x[held, None] * b
        val[key] = z
    val["names"] = np.array(["dino"])
    return val
