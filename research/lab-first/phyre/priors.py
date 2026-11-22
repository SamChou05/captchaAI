"""Transfer simulated placements from the 125 human-study boards to novel variants."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from radius import chance, counts, fixed


def descriptor(level):
    # Five color occupancy channels, each normalized separately.
    channels = []
    for color in ("green", "blue", "purple", "gray", "black"):
        canvas = Image.new("L", (256, 256))
        draw = ImageDraw.Draw(canvas)
        # Boundary walls (the first four) are identical for all boards.
        for obj in level[4:]:
            if obj["color"] != color:
                continue
            x, y = obj["x"], obj["y"]
            if obj["shape"] == "circle":
                r = obj["r"]
                draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
            elif obj["shape"] == "rectangle":
                a = obj.get("angle", 0)
                cs, sn = np.cos(a), np.sin(a)
                pts = []
                for u, v in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
                    i = u * obj["w"] / 2
                    j = v * obj["h"] / 2
                    pts.append((x + i * cs - j * sn, y + i * sn + j * cs))
                draw.polygon(pts, fill=255)
            elif obj["shape"] == "jar":
                a = obj.get("angle", 0)
                cs, sn = np.cos(a), np.sin(a)
                for verts in obj["vertices"]:
                    draw.polygon(
                        [
                            (
                                x + (v["x"] - x) * cs - (v["y"] - y) * sn,
                                y + (v["x"] - x) * sn + (v["y"] - y) * cs,
                            )
                            for v in verts
                        ],
                        fill=255,
                    )
            else:
                raise ValueError(obj["shape"])
        pixels = np.asarray(
            canvas.resize((24, 24), Image.Resampling.BOX), dtype="float32"
        )
        vec = gaussian_filter(pixels, 1).ravel()
        channels.append(vec / max(np.linalg.norm(vec), 1))
    return np.concatenate(channels)


def estimate(ids, out):
    groups = np.array([s[:5] for s in ids])
    mats = np.array([np.mean(out[groups == g], axis=0) for g in sorted(set(groups))])
    samples = np.random.default_rng(73).integers(len(mats), size=(10000, len(mats)))
    ci = np.quantile(mats[samples].mean(1), [0.025, 0.975])
    return [float(out.mean()), *ci.tolist()]


def transfer(states, train, test, ranks):
    # Each demonstration is an independent uniform draw in its source board.
    # With a B-try budget we retain the first success, if one is found.
    # Conditional on finding any, the retained index is uniform over successes.
    # Integrate exactly over draws and legality-based fallback in neighbor order.
    bank = {}
    names = ["one_unfiltered", "one_win_10", "one_win_100", "one_win_unrestricted"]
    for uid in train:
        state = states[uid]
        legal = np.flatnonzero(state != 0)
        wins = np.flatnonzero(state > 0)
        assert len(wins)
        prob = [
            chance(np.array([len(wins)]), np.array([len(legal)]), k)[0]
            for k in (10, 100)
        ]
        bank[uid] = (legal, wins, np.array([1, *prob, 1.0]))
    out = {
        "source": len(train),
        "target": len(test),
        "expected_retained": dict(
            zip(
                names,
                np.sum([v[2] for v in bank.values()], axis=0).tolist(),
                strict=True,
            )
        ),
    }
    for same, tag in [(True, "within"), (False, "cross")]:
        hits = []
        for uid, ranking in zip(test, ranks, strict=True):
            neighbors = [
                train[k] for k in ranking if (train[k][:5] == uid[:5]) == same
            ][:5]
            target = states[uid]
            uniform = (target > 0).sum() / (target != 0).sum()
            predicted = np.full(len(names), uniform)
            for s in neighbors[::-1]:
                legal, wins, prob = bank[s]
                free = target[legal]
                success = target[wins]
                attempt = np.array([(free != 0).mean()] + [(success != 0).mean()] * 3)
                hit = np.array([(free > 0).mean()] + [(success > 0).mean()] * 3)
                predicted = prob * hit + (1 - prob * attempt) * predicted
            # More intensive memory, all labels from 10k shared actions per source.
            score = sum(
                (states[s][:10000] > 0) / (1 + j) for j, s in enumerate(neighbors)
            )
            score[target[:10000] == 0] = -1
            mem = np.mean(target[:10000][score == score.max()] > 0)
            hits.append([*predicted, mem, uniform, predicted[2] - predicted[0]])
        colnames = [*names, "memory_10k", "uniform", "filtered100_minus_unfiltered"]
        out[tag] = {
            k: estimate(test, v)
            for k, v in zip(colnames, np.array(hits).T, strict=True)
        }
    return out


def neighbors(levels, train, test):
    x = np.stack([descriptor(levels[u]) for u in train])
    y = np.stack([descriptor(levels[u]) for u in test])
    sim = 2 * y @ x.T
    return np.argsort((x**2).sum(1) - sim, axis=1, kind="stable"), np.argsort(
        (y**2).sum(1) - sim.T, axis=1, kind="stable"
    )


def policy(states, neighbors, choices):
    # Corresponding indices refer to identical actions on all boards. Only consult
    # outcomes from the source neighbors while ranking. Already-legal candidate pool.
    score = np.zeros(len(choices))
    for j, uid in enumerate(neighbors):
        score += (states[uid][choices] > 0) / (1 + j)
    order = choices[np.argsort(-score, kind="stable")]
    return order[:10]


def matched(levels, states, pixels, train, study, ranks):
    radius = fixed(states, pixels, train)
    template = np.array([k[:5] for k in train])
    succ, _n = counts(states, pixels, train)
    rtemplate = {
        t: int(np.argmax((succ[template == t] > 0).sum(0))) for t in set(template)
    }
    rcross = {
        t: int(np.argmax((succ[template != t] > 0).sum(0))) for t in set(template)
    }
    probes = []
    for uid, rank in zip(study, ranks, strict=True):
        status = states[uid]
        actions = {}
        native = {}
        for context in ["within", "cross"]:
            r = radius if context == "within" else rcross[uid[:5]]
            nearby = [
                train[k]
                for k in rank
                if (template[k] == uid[:5]) == (context == "within")
            ][:10]
            candidates = np.flatnonzero(status != 0)
            fixed_ids = candidates[pixels[candidates, 2] == r]
            for arm, choices in [
                ("fixed", fixed_ids),
                ("variable", candidates[: len(fixed_ids)]),
                ("wide", candidates[:10000]),
            ]:
                indices = policy(states, nearby, choices)
                name = context + "_" + arm
                native[name] = (status[indices] > 0).astype(int).tolist()
                for j, index in enumerate(indices):
                    actions[name + "_" + str(j)] = pixels[index].tolist()
        probes.append(
            {
                "id": uid,
                "bodies": levels[uid],
                "actions": actions,
                "native": native,
                "fixed_within_template_radius": rtemplate[uid[:5]],
                "has_win_template_radius": bool(
                    np.any(status[pixels[:, 2] == rtemplate[uid[:5]]] > 0)
                ),
            }
        )

    return probes
