"""Test the incremental value of visible reversal timing for whole-pair preferences."""

import collections
import hashlib
import json

import numpy as np
from rank import feature_sets, label_scores, ridge

from reversals import ROOT, both, robust, times

CACHE = ROOT.parent / "ranking"
WR = ROOT.parent / "worldreward"
BASIC = [
    "local_p",
    "p_before",
    "p_after",
    "local_cosine",
    "local_speed",
    "pre_support",
    "post_support",
    "pre_level",
    "post_level",
    "avg_speed",
    "detected",
]
TIME = ["on_time", "less_late", "less_overshoot", "less_anticipation"]
EXTRA = [
    "earlier",
    "robust_earlier",
    "robust_on_time",
    "overshoot_all",
    "paired_amplitude",
]


def check(data):
    groups = {
        r["pair_id"]: r["group_id"]
        for r in map(json.loads, (WR / "scene_groups.jsonl").read_text().splitlines())
    }
    for group, key, split in zip(data["groups"], data["ids"], data["split"]):
        assert group == groups[key]
        v = (
            int.from_bytes(
                hashlib.sha256(("joystick-split-v1:" + group).encode()).digest()[:4],
                "big",
            )
            % 20
        )
        assert split == ("train" if v < 10 else "dev" if v < 13 else "test")


def matrices(data, index):
    attrs = np.concatenate([data["x"], data["align"]], axis=-1)
    names = data["names"].tolist()
    speed = attrs[..., names.index("speed")]
    cos = attrs[..., names.index("field_cosine")]
    prob = np.take_along_axis(data["probs"], data["actions"][..., None], axis=-1)[
        ..., 0
    ]
    features = []
    support = []
    for i, pid in enumerate(data["ids"]):
        events = index.get(pid, [])
        info = collections.defaultdict(list)
        for r in events:
            l = r["left"]["primary"]
            b = r["right"]["primary"]
            s = r["frame"] // 8
            assert r["token"] == data["tokens"][data["actions"][i, 0, s]]
            for k, a in [
                ("local_p", prob),
                ("local_cosine", cos),
                ("local_speed", speed),
            ]:
                side = a[i, :, s - 2 : s + 2].mean(-1)
                info[k].append(float(side[0] - side[1]))
            for k, t in [("p_before", s - 1), ("p_after", s)]:
                info[k].append(float(prob[i, 0, t] - prob[i, 1, t]))
            for k in BASIC[5:]:
                info[k].append(float(l[k]) - float(b[k]))
            info["overshoot_all"].append(b["overshoot"] - l["overshoot"])
            if both(r):
                u, v = times(r)
                info["on_time"].append(abs(v) - abs(u))
                info["less_late"].append(max(0, v) - max(0, u))
                info["earlier"].append(v - u)
                info["less_overshoot"].append(b["overshoot"] - l["overshoot"])
                info["less_anticipation"].append(b["anticipation"] - l["anticipation"])
                info["paired_amplitude"].append(l["avg_speed"] - b["avg_speed"])
                if robust(r):
                    info["robust_earlier"].append(v - u)
                    info["robust_on_time"].append(abs(v) - abs(u))
        support.append([len(events), len(info["earlier"]), len(info["robust_earlier"])])
        features.append(
            [float(np.mean(info[k])) if info[k] else 0 for k in BASIC + TIME + EXTRA]
        )
    return np.asarray(support), np.asarray(features)


def build():
    base = dict(np.load(CACHE / "base.npz"))
    strong = dict(np.load(CACHE / "largejoint.npz"))
    check(strong)
    check(base)
    assert np.array_equal(base["ids"], strong["ids"])
    events = collections.defaultdict(list)
    for ev in map(json.loads, (ROOT / "events.jsonl").read_text().splitlines()):
        events[ev["pair_id"]].append(ev)
    support, x = matrices(strong, events)
    vals = {k: v for k, v in zip(BASIC + TIME + EXTRA, x.T)}
    sets, raw = feature_sets(strong)
    bs, br = feature_sets(base)
    auto = {
        k: vals[k]
        for k in (
            "earlier",
            "on_time",
            "less_overshoot",
            "less_anticipation",
            "robust_earlier",
            "robust_on_time",
            "paired_amplitude",
            "local_p",
            "p_after",
            "detected",
            "overshoot_all",
        )
    }
    auto.update(
        speed=raw["speed"],
        prob=raw["prob"],
        base_prob=br["prob"],
        field=raw["field_cosine"],
    )
    global_x = np.column_stack(
        [sets["compact"], br["prob"], br["logp"], br["agreement"]]
    )
    local = np.column_stack(
        [global_x, *[vals[k] for k in BASIC], vals["paired_amplitude"]]
    )
    time = x[:, len(BASIC) : len(BASIC) + len(TIME)]
    xx = {
        "id": sets["id"],
        "global": global_x,
        "local": local,
        "time_only": time,
        "global_time": np.column_stack([global_x, time]),
        "local_time": np.column_stack([local, time]),
        "local_onset_only": np.column_stack([local, time[:, :2]]),
        "local_tail_only": np.column_stack([local, time[:, 2:]]),
        "original_compact": bs["compact"],
    }
    y = label_scores(WR / "labels.jsonl", strong["ids"])
    return strong, support, xx, auto, y


def hits(y, score):
    return (np.sign(score) * y + 1) / 2


def bs(y, score):
    return (np.clip(score, -1, 1) - y) ** 2 / 4


def metrics(y, score, prob=True):
    t = {
        "correct": float(hits(y, score).sum()),
        "ties": int((score == 0).sum()),
        "n": len(y),
        "accuracy": float(hits(y, score).mean()),
    }
    if prob:
        t["brier"] = float(bs(y, score).mean())
    return t


def balanced_score(y, score, models):
    cutoff = np.where(models[:, 0] == np.sort(models, axis=1)[:, 0], 1, -1)
    zy = y * cutoff
    zs = score * cutoff
    group = np.sort(models, axis=1)
    records = []
    for g in np.unique(group, axis=0):
        ix = np.all(group == g, axis=1)
        a = zs[ix & (zy > 0)]
        b = zs[ix & (zy < 0)]
        if len(a) and len(b):
            success = (np.sign(a[:, None] - b[None, :]) + 1) / 2
            records.append((len(a) + len(b), success.size, success.mean()))
    if not records:
        return None
    n, w, v = np.asarray(records).T
    return {
        "matchups": len(records),
        "pairs": int(n.sum()),
        "auc": float(np.average(v, weights=w)),
        "macro_auc": float(np.mean(v)),
    }


def differences(y, base, updated):
    return np.array(
        [
            100 * (hits(y, updated) - hits(y, base)).mean(),
            (bs(y, base) - bs(y, updated)).mean(),
        ]
    )


def compare(data, y, xx, fit, test, old, new, method):
    groups = data["groups"]
    rng = np.random.default_rng(91034)
    train = np.flatnonzero(fit)
    valid = np.flatnonzero(test)

    def contrast(t, e):
        a = ridge(xx[old][t], y[t], xx[old][e])
        b = ridge(xx[new][t], y[t], xx[new][e])
        return differences(y[e], a, b)

    def sampler(rows):
        blocks = [rows[groups[rows] == key] for key in sorted(set(groups[rows]))]
        return lambda: np.concatenate(
            [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
        )

    ts, vs = sampler(train), sampler(valid)
    reps = 2000
    if method == "both":
        values = [contrast(ts(), vs()) for _ in range(reps)]
    else:
        a = ridge(xx[old][train], y[train], xx[old])
        b = ridge(xx[new][train], y[train], xx[new])
        values = []
        for _ in range(reps):
            e = vs()
            values.append(differences(y[e], a[e], b[e]))
    pds = [contrast(train, valid), *np.quantile(values, [0.025, 0.975], axis=0)]
    return dict(zip(("gain_pp", "brier_reduction"), np.asarray(pds).T.tolist()))


def run():
    data, support, xx, auto, y = build()
    n, p, r = support.T
    train = data["split"] == "train"
    test = (data["split"] == "test") & (n > 0) & (y != 0)
    candidates = train & (n > 0)
    pred = {key: ridge(v[candidates], y[candidates], v) for key, v in xx.items()}
    for key in ["global", "local", "local_time"]:
        v = xx[key]
        pred["all_train_" + key] = ridge(v[train], y[train], v)
    summary = {}
    for k in ["train", "dev", "test"]:
        idx = (data["split"] == k) & (n > 0)
        summary[k] = {
            "pairs": int(idx.sum()),
            "events": int(n[idx].sum()),
            "both_events": int(p[idx].sum()),
            "families": len(set(data["groups"][idx])),
            "ties": int((y[idx] == 0).sum()),
        }
    out = {"inventory": summary}
    for label, ix in [
        ("all", test),
        ("both_any", test & (p > 0)),
        ("robust", test & (r > 0)),
        ("all_events_both", test & (n == p)),
        ("neither_comparable", test & (p == 0)),
    ]:
        auto_r = {k: metrics(y[ix], v[ix], False) for k, v in auto.items()}
        scored = {k: metrics(y[ix], v[ix]) for k, v in pred.items()}
        flips = np.sign(pred["local"]) != np.sign(pred["local_time"])
        out[label] = {
            "n": int(ix.sum()),
            "families": len(set(data["groups"][ix])),
            "auto": auto_r,
            "fitted": scored,
            "changed": int((ix & flips).sum()),
            "wins": int((ix & flips & (np.sign(pred["local_time"]) == y)).sum()),
        }
    out["balanced_test"] = {
        k: balanced_score(y[test], v[test], data["models"][test])
        for k, v in {**auto, **pred}.items()
    }
    out["intervals"] = {}
    for base, new in [
        ("global", "global_time"),
        ("global", "local"),
        ("local", "local_time"),
    ]:
        out["intervals"][base + " to " + new] = {
            m: compare(data, y, xx, candidates, test, base, new, m)
            for m in ["both", "fixed"]
        }
    out["intervals"]["both_detected_local_time"] = compare(
        data, y, xx, candidates, test & (p > 0), "local", "local_time", "both"
    )
    out["intervals"]["all_train_local_time"] = compare(
        data, y, xx, train, test, "local", "local_time", "both"
    )
    (ROOT / "ranking.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    with (ROOT / "pair_predictions.jsonl").open("w") as stream:
        for j in np.flatnonzero(test):
            stream.write(
                json.dumps(
                    {
                        "pair_id": str(data["ids"][j]),
                        "group": str(data["groups"][j]),
                        "left_label": int(y[j]),
                        "n": int(n[j]),
                        "both": int(p[j]),
                        "robust": int(r[j]),
                        "auto": {k: float(q[j]) for k, q in auto.items()},
                        "learned": {k: float(q[j]) for k, q in pred.items()},
                    }
                )
                + "\n"
            )
    print(out["inventory"])


if __name__ == "__main__":
    run()
