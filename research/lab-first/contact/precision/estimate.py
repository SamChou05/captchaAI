"""Project signed human motor errors and compare precontact label recovery."""

import json
import sys

import numpy as np

from project import ROOT, data, devices, project

SEED = 4128
METRICS = ["pck01", "pck05", "distance"]
WEIGHTS = np.linspace(0, 1, 11)


def summary(error):
    d = np.linalg.norm(error, axis=-1)
    return np.stack([(d <= 0.01).mean(-1), (d <= 0.05).mean(-1), d.mean(-1)], axis=-1)


def broadcast(x):
    return np.broadcast_to(x[:, None, None, None, :], (len(x), 27, 2, 1, 2))


def calibrate(d, guess):
    target = broadcast(d["y"][:, 1])
    prior = broadcast(d["baseline"])
    val = np.stack([summary(prior + a * (guess - prior) - target) for a in WEIGHTS])
    person = np.arange(val.shape[2]) % 5
    # No weights estimated on either test videos or test phone users.
    fitted = np.empty_like(val[0])
    selected = []
    for f in range(5):
        held = d["fold"] == f
        for j in range(5):
            u = person == j
            tr = (~held)[:, None] & ~u
            te = held[:, None] & u
            score = val[..., 0][:, tr].mean(axis=(1, 2))
            best = int(score.argmax())
            selected.append(round(float(WEIGHTS[best]), 1))
            fitted[te] = val[best, te]
    return fitted, selected


def simulate(d, taps):
    score = {}
    alpha = {}
    truth = broadcast(d["y"][:, 1])
    metadata = {}
    for key, p in [
        ("grid", d["object"][:, 1]),
        ("roma", d["baseline"]),
        ("ideal", d["ideal"]),
    ]:
        score[key] = summary(broadcast(p) - truth)
    score["auto_thumb"], alpha["auto_thumb"] = calibrate(
        d, broadcast(d["roma"][:, 0] + d["shift"])
    )

    def add(label, kind, k=20, subset="all", fixed=False):
        a, b = project(d, taps, kind, k, subset, fixed)
        score[label] = summary(a - truth)
        metadata[label] = b
        if label in ["full", "box4", "box8", "track4"]:
            score["shrunk_" + label], alpha[label] = calibrate(d, a)

    for key in ("full", "box2", "box4", "box8", "track4"):
        add(key, key)
    add("scale_only", "box4", fixed=True)
    for key in ("full", "box4"):
        add(key + "_early", key, k=3, subset="early")
        add(key + "_filtered", key, subset="filtered")
        add(key + "_broad", key, k=50)
    score["visible_fallback"] = np.where(
        d["visible"][:, 0, None, None, None], score["box4"], score["roma"]
    )
    return score, metadata, alpha


def intervals(video, values, methods):
    _, group = np.unique(video, return_inverse=True)
    n = len(set(group))
    p = 27
    rng = np.random.default_rng(SEED)
    ws = rng.multinomial(n, [1 / n] * n, 5000)[:, group].astype(float)
    ws /= ws.sum(1, keepdims=True)
    wp = rng.multinomial(p, [1 / p] * p, 5000) / p
    out = {}
    for a, b in methods:
        if b not in values or a not in values:
            continue
        delta = (values[a] - values[b]).mean(axis=2)
        c = {}
        for j, key in enumerate(METRICS):
            z = delta[:, :, j]
            draws = ((ws @ z) * wp).sum(1)
            c[key] = {
                "point": float(z.mean()),
                "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        out[a + " minus " + b] = c
    return out


def stats(src):
    score = src.mean(axis=(0, 1, 2))
    return {k: float(v) for k, v in zip(METRICS, score, strict=True)}


def report(d, score, mask, arms):
    values = {k: v[mask] for k, v in score.items() if k in arms}
    output = {k: stats(p) for k, p in values.items()}
    compare = [("box4", k) for k in ["grid", "roma", "full", "ideal", "scale_only"]] + [
        ("full", "grid"),
        ("box8", "box4"),
        ("track4", "roma"),
        ("shrunk_full", "roma"),
        ("shrunk_box4", "roma"),
        ("shrunk_box8", "roma"),
        ("shrunk_track4", "roma"),
        ("shrunk_box4", "auto_thumb"),
        ("shrunk_box4", "shrunk_full"),
    ]
    return {
        "n": int(mask.sum()),
        "scores": output,
        "differences": intervals(d["video"][mask], values, compare),
    }


def run(check):
    d = data()
    taps = devices()
    score, metadata, alpha = simulate(d, taps)
    report_all = report(d, score, np.ones(len(d["id"]), bool), score.keys())
    arms = [
        "grid",
        "roma",
        "ideal",
        "full",
        "box4",
        "box8",
        "track4",
        "shrunk_box4",
        "shrunk_track4",
        "auto_thumb",
    ]
    result = {
        "devices": {k: v.stats for k, v in taps.items()},
        "layout": metadata,
        "alpha": alpha,
        "all": report_all,
        "thumb_visible": report(d, score, d["visible"][:, 0], arms),
        "both_visible": report(d, score, d["visible"].all(axis=1), arms),
        "separate_phones": {
            name: {key: stats(value[:, :, j : j + 1]) for key, value in score.items()}
            for j, name in enumerate(taps)
        },
    }
    dest = ROOT / "results.json"
    if check:
        assert json.loads(dest.read_text()) == result
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n")
    for k, line in report_all["scores"].items():
        print(
            k,
            round(100 * line["pck01"], 2),
            round(100 * line["pck05"], 2),
            round(100 * line["distance"], 2),
        )


if __name__ == "__main__":
    run("--check" in sys.argv)
