"""Noisy thumb selection, exact-thumb selection and the withheld-index oracle."""

import json
import sys

import numpy as np

from estimate import broadcast, intervals, stats, summary
from project import ROOT, data, devices, layout, physical, quantiles, tap_samples


def gather(arr, idx):
    row = np.arange(len(arr)).reshape((len(arr),) + (1,) * (idx.ndim - 1))
    return arr[row, idx]


def candidates(d):
    proposals = np.stack([d[k] for k in ("roma", "roma_box", "object")], axis=1)
    thumb = proposals[:, :, 0]
    index = proposals[:, :, 1]
    vector = d["identity"][:, 1] - d["identity"][:, 0]
    implied = index - vector[:, None]
    return index, {"native": thumb, "implied": implied}


def nearest(touch, inside, dots, inview):
    delta = touch[..., None, :] - dots[:, None, None, None, :, :]
    dist = (delta**2).sum(-1)
    dist = np.where(inview[:, None, None, None, :], dist, np.inf)
    best = dist.argmin(axis=-1)
    return np.where(inside, best, 0)


def predict(d, phones):
    index, dots = candidates(d)
    distance = np.linalg.norm(index - d["y"][:, 1, None], axis=2)
    truth = broadcast(d["y"][:, 1])
    out = {}
    for j, k in enumerate(("roma", "box", "grid")):
        out[k] = summary(broadcast(index[:, j]) - truth)
    medoid = (
        np.linalg.norm(index[:, :, None, :] - index[:, None, :, :], axis=-1)
        .sum(-1)
        .argmin(-1)
    )
    consistent = np.linalg.norm(dots["implied"] - dots["native"], axis=-1).argmin(-1)
    fixed = np.empty(len(index), dtype=int)
    for fold in range(5):
        test = d["fold"] == fold
        fixed[test] = (distance[~test] <= 0.01).sum(0).argmax()
    decisions = {
        "index_oracle": distance.argmin(axis=1),
        "selected_cv": fixed,
        "medoid": medoid,
        "consistent": consistent,
    }
    for name, points in dots.items():
        decisions["exact_" + name] = np.linalg.norm(
            points - d["y"][:, 0, None], axis=-1
        ).argmin(-1)
    for name, idx in decisions.items():
        out[name] = summary(broadcast(gather(index, idx)) - truth)
    for display in ["full", "box4", "track4", "track8"]:
        lo, size, _ = layout(d, display)
        click, inside, _ = tap_samples(d, phones, display)
        for typ, points in dots.items():
            inview = (
                (points >= lo[:, None, :])
                & (points <= lo[:, None, :] + size[:, None, :])
            ).all(-1)
            chosen = nearest(click, inside, points, inview)
            out[typ + "_" + display] = summary(gather(index, chosen) - truth)
    return out, decisions


def units(d, phones):
    index, dots = candidates(d)
    truth = d["y"][:, 1]
    errors = np.linalg.norm(index - truth[:, None], axis=-1)
    report = {}
    for tolerance in [0.01, 0.05]:
        good = errors <= tolerance
        active = good.any(1) & (~good).any(1)
        report[str(tolerance)] = result = {
            "all_good": int(good.all(1).sum()),
            "all_miss": int((~good.any(1)).sum()),
            "decision_matters": int(active.sum()),
            "baseline_mixed_hits": int(good[active, 0].sum()),
            "possible_additional_hits": int(np.sum(good.any(1) & ~good[:, 0])),
            "can_lose": int(np.sum(good[:, 0] & (~good).any(1))),
            "uniform_random_success_on_mixed": float(good[active].mean()),
            "separation": {},
        }
        for typ, loc in dots.items():
            gap = np.linalg.norm(loc[:, :, None, :] - loc[:, None, :, :], axis=-1)
            opposite = good[:, :, None] != good[:, None, :]
            gap = np.where(opposite, gap, np.inf).min(axis=(1, 2))
            result["separation"][typ] = {}
            for layout_key in ["full", "box4"]:
                sizes = []
                for phone in phones.values():
                    _, scale = physical(d, phone.screen, layout_key)
                    sizes.extend((gap / scale.ravel())[active])
                result["separation"][typ][layout_key] = quantiles(sizes)
    return report


def details(d, values, mask):
    test = {k: v[mask] for k, v in values.items()}
    combos = [(k, "roma") for k in test if k != "roma"]
    combos.extend(
        [
            ("native_box4", "medoid"),
            ("implied_box4", "medoid"),
            ("implied_box4", "native_box4"),
            ("implied_box4", "consistent"),
            ("native_box4", "consistent"),
        ]
    )
    return {
        "n": int(mask.sum()),
        "rates": {k: stats(v) for k, v in test.items()},
        "diff": intervals(d["video"][mask], test, combos),
    }


def run():
    d = data()
    phones = devices()
    vals, _ = predict(d, phones)
    return {
        "all": details(d, vals, np.ones(len(d["id"]), bool)),
        "thumb_visible": details(d, vals, d["visible"][:, 0]),
        "both_visible": details(d, vals, d["visible"].all(axis=1)),
        "headroom": units(d, phones),
    }


if __name__ == "__main__":
    src = run()
    file = ROOT / "choices.json"
    if "--check" in sys.argv:
        assert json.loads(file.read_text()) == src
    else:
        file.write_text(json.dumps(src, indent=2) + "\n")
    print({k: round(r["pck01"], 4) for k, r in src["all"]["rates"].items()})
