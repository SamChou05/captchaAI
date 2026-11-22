"""Use a passing point to choose a removal location with independent audience support."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import D, admissible, folds, late_points, panels, point_hits, region_key

yy, xx = np.indices((D, D), dtype=float).reshape(2, -1)
STEPS = [("none", 0)] + [
    (t, w) for t in ("point", "region") for w in (0.1, 0.25, 0.5, 1.0)
]


def bump(pos):
    return np.exp(-((pos // D - yy) ** 2 + (pos % D - xx) ** 2) / 50)


def scale(x):
    v = np.maximum(x.ravel(), 0)
    return v / max(v.max(), 1e-9)


def fields(support, model, external, points):
    raw = support.reshape(D, D)
    smooth = scale(gaussian_filter(raw, 2))
    wide = scale(gaussian_filter(raw, 5))
    a = scale(zoom(model, 4, order=1, grid_mode=True, mode="nearest"))
    b = scale(
        zoom(external.astype(np.float32), 4, order=1, grid_mode=True, mode="nearest")
    )
    codex = bump(points["codex1"])
    qwen = bump(points["qwen1"])
    combo = (a + b + codex + qwen) / 4
    main = {
        "history_raw": scale(raw) + smooth * 1e-6,
        "history_smooth": smooth,
        "history_wide": wide,
        "key_estimate": a,
        "specialist": b,
        "codex": codex,
        "qwen": qwen,
        "model_mean": combo,
    }
    for name, cue in [
        ("all", combo),
        ("key_estimate", a),
        ("specialist", b),
        ("codex", codex),
    ]:
        for amt in (0.2, 0.5):
            main[f"history_{name}_{amt}"] = smooth * (1 - amt) + amt * cue
    return list(main), np.stack(list(main.values())).astype(np.float32), combo


def data(root):
    marks = panels(root / "marks.npz")
    d = dict(np.load(root / "dense.npz"))
    visual = dict(zip(d["ids"], d["features"][:, :, :, 0], strict=True))
    auto = dict(np.load("automatic.npz"))
    late = late_points(root / "automatic_late.npz")
    standing = late_points(root / "automatic_late_standing.npz")
    info = {}
    for uid, surface, points in zip(
        auto["ids"], auto["surface"], auto["points"], strict=True
    ):
        locations = dict(zip(auto["names"], points, strict=True))
        locations.update(late_blind=late[uid], late_standing=standing[uid])
        info[uid] = (surface, visual[uid], locations)
    return marks, info


def updates(base, labels, loc):
    spot = bump(loc).astype(np.float32)
    inside = labels == labels[loc]
    places = [base.argmax(1)]
    for mode, amount in STEPS[1:]:
        if mode == "region":
            # Full weight means take the best prior location within the named region.
            val = base + inside * (2 * amount)
        else:
            val = (1 - amount) * base + amount * spot
        places.append(val.argmax(1))
    return np.stack(places, axis=1)


def fit(marks, model):
    cal = {}
    for uid, (early, train, _, _) in marks.items():
        labels = region_key(early)
        if not labels.any():
            continue
        names, base, combo = fields(early["mask"].mean(0), *model[uid])
        pseudo = np.where(labels > 0, combo, -np.inf).argmax()
        fixed = updates(base, labels, pseudo)
        count = train["mask"].sum(0)
        slots = len(train["point"])
        score = np.zeros((2, *fixed.shape))
        for mask, loc in zip(train["mask"], train["point"], strict=True):
            if loc < 0 or not labels[loc]:
                continue
            other = (count - mask) / (slots - 1)
            human = updates(base, labels, loc)
            score[0] += other[human] / slots
            score[1] += other[fixed] / slots
        cal[uid] = score
    group = folds(marks)
    models = {}
    for fold in range(5):
        x = sum(score for uid, score in cal.items() if group[uid] != fold)
        best = x[0, :, 0].argmax()
        human = x[0, best, :].argmax()
        pseudo = x[1, best, :].argmax()
        region = [i for i, (k, _) in enumerate(STEPS) if k != "point"]
        region_step = region[x[0, best, region].argmax()]
        models[fold] = {
            "base": int(best),
            "update": int(human),
            "region": int(region_step),
            "pseudo": int(pseudo),
            "base_name": names[best],
        }
    return models


def recommend(early, cal, model, cfg, labels, rich):
    old = early["mask"]
    if rich:
        old = np.vstack([old, cal["mask"]])
    names, base, combo = fields(old.mean(0), *model)
    best = cfg["base"]
    guided = base[best : best + 1]
    loc = np.where(labels > 0, combo, -np.inf).argmax()
    pseudo = updates(guided, labels, loc)[0]
    fixed = {
        k: int(base[names.index(k)].argmax())
        for k in ["history_raw", "history_smooth", "key_estimate", "model_mean"]
    }
    fixed.update({k: int(model[2][k]) for k in ("late_blind", "late_standing")})
    fixed["base"] = int(guided.argmax())
    fixed["pseudo"] = int(pseudo[cfg["pseudo"]])
    fixed["constrained_model"] = int(loc)

    def choose(pos):
        opts = updates(guided, labels, pos)[0]
        return {
            **fixed,
            "human": int(opts[cfg["update"]]),
            "region": int(opts[cfg["region"]]),
            "copy": int(pos),
        }

    return choose


def observations(marks, model, cfg):
    fold = folds(marks)
    for uid, (early, cal, visitor, target) in marks.items():
        labels = region_key(early)
        if not labels.any():
            continue
        key = admissible(early, 2)
        possible = point_hits(key, cal["point"])
        high = possible.mean() >= 0.8
        nonempty = possible.sum() / max(1, np.sum(cal["point"] >= 0)) >= 0.8
        for rich in [False, True]:
            choose = recommend(early, cal, model[uid], cfg[fold[uid]], labels, rich)
            for user, loc in zip(visitor["worker"], visitor["point"], strict=True):
                if loc < 0 or not labels[loc]:
                    continue
                selected = choose(loc)
                result = {k: target["mask"][:, v] for k, v in selected.items()}
                yield {
                    "id": uid,
                    "rich": rich,
                    "visitor": int(user),
                    "target": target["worker"],
                    "nonblank": target["point"] >= 0,
                    "weight": 1 / len(visitor["worker"]),
                    "high_cal": high,
                    "high_nonempty": nonempty,
                    "multiple": labels.max() > 1,
                    "changed_region": labels[selected["base"]]
                    != labels[selected["human"]],
                    "selected": selected,
                    "hits": result,
                }
