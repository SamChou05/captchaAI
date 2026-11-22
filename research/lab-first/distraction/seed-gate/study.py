"""Replay photo suggestion ranking with a limited, shared key for grading and training."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "confirm"), str(ROOT)]
import run as original

N = 64
BOOT = 1000
RADII = (0.15, 0.35)
PANELS = (1, 2, 3)


def inputs(folder, new):
    with np.load(folder / "marks.npz") as d:
        raw = {
            key: d[key]
            for key in (
                "id",
                "panel",
                "worker",
                "x",
                "y",
                "position",
                "first_assignment",
                "seconds",
            )
        }
    with np.load(folder / "options.npz") as d:
        locations = dict(zip(d["ids"], d["points"][:, 0 if new else 6]))
    result = [r for r in original.tables(folder, new) if len(r["panel"][0]["workers"])]
    rng = np.random.default_rng(901)
    for r in result:
        r["point"] = locations[r["id"]]
        for k in (0, *PANELS):
            p = r["panel"][k]
            ix = (raw["id"] == r["id"]) & (raw["panel"] == k)
            assert np.array_equal(raw["worker"][ix], p["workers"])
            p["pos"] = np.stack((raw["x"][ix], raw["y"][ix]), axis=1)
            p["first"] = (raw["position"][ix] == 1) & raw["first_assignment"][ix]
            p["seconds"] = raw["seconds"][ix]
        count = len(r["panel"][0]["workers"])
        assert count >= 3
        r["keys"] = rng.random((N if new else 16, count)).argsort(axis=1)[:, :3]
    return result


def passes(seeds, coords, radius):
    """Broadcast seeds [draw,key,xy] and responses [draw or 1,visitor,xy]. NaN means keep."""
    blank_key = np.isnan(seeds[:, :, 0])
    blank_reply = np.isnan(coords[:, :, 0])
    dist2 = np.square(seeds[:, :, None, :] - coords[:, None, :, :]).sum(-1)
    return np.any(
        (dist2 <= radius**2) | (blank_key[:, :, None] & blank_reply[:, None, :]), axis=1
    )


def key_info(r, nkey, radius):
    p = r["panel"][0]
    ix = r["keys"][:, :nkey]
    seed = p["pos"][ix]
    summary = p["features"][ix, :3].mean(axis=1)
    model = passes(seed, r["point"][None, None, :], radius)[:, 0]
    keep = np.isnan(seed[:, :, 0]).any(axis=1)
    proposer_pass = keep if r["conf"] == 0 else model
    return seed, np.column_stack((summary, model, keep)), proposer_pass


def pool(r, panels, key):
    return np.concatenate([r["panel"][k][key] for k in panels])


def features(items, panels, nkey, arrivals, radius):
    rng = np.random.default_rng(411)
    arms = {
        v: []
        for v in (
            "seed",
            "flag",
            "key_replay",
            "pass_detail",
            "all_detail",
            "hard_detail",
        )
    }
    for r in items:
        seed, summary, model_ok = key_info(r, nkey, radius)
        positions = pool(r, panels, "pos")
        assert len(positions) >= arrivals
        n = len(seed)
        ix = rng.random((n, len(positions))).argsort(axis=1)[:, :arrivals]
        ok = passes(seed, positions[ix], radius)
        signal = pool(r, panels, "features")[ix, :3]
        visible = (signal * ok[:, :, None]).mean(axis=1)
        base = np.column_stack((np.tile(r["x"], (n, 1)), summary))
        flag = np.column_stack((base, ok.mean(axis=1)))
        arms["seed"].append(base)
        arms["flag"].append(flag)
        arms["key_replay"].append(
            np.column_stack((flag, summary[:, :3] * ok.mean(axis=1, keepdims=True)))
        )
        arms["pass_detail"].append(np.column_stack((flag, visible)))
        arms["all_detail"].append(np.column_stack((flag, signal.mean(axis=1))))
        arms["hard_detail"].append(
            np.column_stack((flag, visible * (~model_ok)[:, None]))
        )
    return {k: np.stack(v, axis=1) for k, v in arms.items()}


def ci(a):
    return (
        np.stack([a[0], *np.quantile(a[1:], [0.025, 0.975], axis=0)], axis=-1)
        .round(7)
        .tolist()
    )


def rank(old, items, nkey, arrivals, radius):
    users, weights = original.bootstrap(items, BOOT)
    scores = {}
    train = {k: features(old, [k], nkey, arrivals, radius) for k in PANELS}
    direct = np.stack([r["direct"] for r in items])
    for hold in PANELS:
        u, v = [k for k in PANELS if k != hold]
        test = features(items, [u, v], nkey, arrivals, radius)
        truth = original.targets(items, hold, users)
        for name, x in test.items():
            pred = np.mean(
                [
                    original.model(train[a][name], original.source(old, b), x)
                    for a, b in [(u, v), (v, u)]
                ],
                axis=0,
            )
            s = original.score((pred + direct) / 2, truth, weights)
            scores[name] = scores.get(name, 0) + s / len(PANELS)
    return {
        "scores": {k: v[0].tolist() for k, v in scores.items()},
        "difference_and_ci": {
            a + " minus " + b: ci(scores[a] - scores[b])
            for a, b in [
                ("flag", "seed"),
                ("pass_detail", "flag"),
                ("pass_detail", "key_replay"),
                ("pass_detail", "seed"),
                ("all_detail", "flag"),
                ("all_detail", "pass_detail"),
                ("hard_detail", "flag"),
            ]
        },
    }


def read_blind(path, items):
    answers = {}
    with path.open() as f:
        for key, action, x, y in csv.reader(f):
            assert key not in answers
            if action == "remove":
                xy = np.array([float(x), float(y)]) / 100
                assert ((xy >= 0) & (xy <= 1)).all()
            else:
                assert action in ("keep", "unsure", "skip", "invalid") and not x and not y
                xy = np.full(2, np.nan)
            answers[key] = (action, xy)
    assert set(answers) == {r["id"] for r in items}
    return answers


def approval(items, readers, nkey, radius):
    users, photos = original.bootstrap(items, BOOT)
    report = {}
    for subset in ("all", "proposer_failed"):
        numer, denom = {}, {}
        keys_total = 0
        for j, r in enumerate(items):
            seed, summary, model = key_info(r, nkey, radius)
            use = ~model if subset == "proposer_failed" else np.ones(N, dtype=bool)
            keys_total += int(use.sum())
            if not use.any():
                continue
            coords = pool(r, PANELS, "pos")
            active = ~np.isnan(coords[:, 0])
            first = pool(r, PANELS, "first")
            workers = users[:, pool(r, PANELS, "workers")]
            w = workers / workers.sum(axis=1, keepdims=True)
            eligible = passes(seed[use], coords[None], radius).mean(axis=0)
            rates = {
                "human": (w @ eligible, 1),
                "human_nonblank": (w @ (eligible * active), w @ active),
                "first_photo": (w @ (eligible * first), w @ first),
                "proposer": (model[use].mean(), 1),
                "always_point": (summary[use, -2].mean(), 1),
                "always_keep": (summary[use, -1].mean(), 1),
            }
            for name, reader in readers.items():
                action, xy = reader[r["id"]]
                rate = (
                    passes(seed[use], xy[None, None, :], radius).mean()
                    if action in ("keep", "remove")
                    else 0.0
                )
                rates[name] = (rate, 1)
            weight = photos[:, j] * use.sum()
            for k, (val, amount) in rates.items():
                numer[k] = numer.get(k, 0) + weight * val
                denom[k] = denom.get(k, 0) + weight * amount
        # First-photos are rare. A resample can have none eligible.
        values = {
            k: np.divide(
                v,
                denom[k],
                out=np.full_like(v, np.nan, dtype=float),
                where=denom[k] > 0,
            )
            for k, v in numer.items()
        }
        report[subset] = {
            "key_draws": keys_total,
            "pass_rates": {
                k: float(v[0]) if np.isfinite(v[0]) else None for k, v in values.items()
            },
            "human_minus_comparator": {
                k: ci(values["human"] - values[k])
                for k in ("always_keep", "proposer", *readers)
            },
        }
    return report


def main():
    old, items = inputs(ROOT, False), inputs(ROOT / "confirm", True)
    assert len(old) == 256 and len(items) == 80
    readers = {
        name: read_blind(HERE / filename, items)
        for name, filename in (("blind", "answers.csv"), ("qwen", "qwen.csv"))
    }
    first_times = np.concatenate(
        [pool(r, PANELS, "seconds")[pool(r, PANELS, "first")] for r in items]
    )
    people = np.concatenate([pool(r, PANELS, "workers") for r in items])
    out = {
        "metrics": ["top_half_support", "offer_versus_keep"],
        "later_responses": len(people),
        "later_people": len(np.unique(people)),
        "first_photo_count": len(first_times),
        "median_first_brush_seconds": float(np.median(first_times)),
        "fresh_model_actions": {
            name: {
                k: sum(action == k for action, _ in reader.values())
                for k in ("remove", "keep", "unsure", "skip", "invalid")
            }
            for name, reader in readers.items()
        },
        "approval": {},
        "ranking": {},
    }
    for nkey in (1, 3):
        for radius in (*RADII, 1.42):
            key = f"{nkey}_seeds_radius_{radius}"
            out["approval"][key] = approval(items, readers, nkey, radius)
            if radius in RADII:
                for arrivals in (1, 3):
                    out["ranking"][key + f"_{arrivals}_arrivals"] = rank(
                        old, items, nkey, arrivals, radius
                    )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
