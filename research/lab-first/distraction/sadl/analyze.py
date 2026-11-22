"""Replay sparse supervision of SADL candidates from the pinned public release."""

import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

DATA_HASH = "b71cfc3a661fdd49e579ebe29080c4c05ef52163f3cb1050bc0713b40241d673"
MODELS = [
    "GPT-4.1",
    "Gemini 3 Pro",
    "GPT-4o",
    "Qwen3-VL-235B",
    "Molmo2-8B",
    "Llama-4-Scout",
    "Pixtral-12B",
]
PROXIES = ["GroundingDINO", "U²-Net", "CLIP-image", "CLIP-text"]
PEOPLE = {"man", "woman", "person", "child"}
OBJECTS = {
    "cat",
    "dog",
    "bird",
    "horse",
    "elephant",
    "giraffe",
    "sheep",
    "cow",
    "bear",
    "zebra",
    "monkey",
    "squirrel",
    "duck",
    "rabbit",
    "lion",
    "tiger",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
    "airplane",
    "train",
    "boat",
    "clock",
    "laptop",
    "computer",
    "television",
    "phone",
    "table",
    "chair",
    "sofa",
    "bed",
    "sink",
    "mirror",
    "bottle",
    "glass",
    "cup",
    "plate",
    "bowl",
    "fork",
    "spoon",
    "pizza",
    "sandwich",
    "hamburger",
    "cake",
    "bread",
    "apple",
    "banana",
    "salad",
    "donut",
    "broccoli",
    "carrot",
}
BUDGETS = [32, 128, 512, 2048]
REPEATS = 20
METRICS = [
    "hit",
    "forced_hit_if_d",
    "none_if_no_d",
    "erase_excluded",
    "brier",
    "none_rate",
    "hit_if_mixed",
    "none_if_no_d_nonempty",
]


def read_source(source):
    data = Path(source).read_bytes()
    if sha256(data).hexdigest() != DATA_HASH:
        raise ValueError("Expected pinned all_data.json")
    return json.loads(data)


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def geometry(image, subject, item):
    width, height = image["image_size"]["width"], image["image_size"]["height"]

    def norm(box):
        x, y, w, h = box or [0, 0, 0, 0]
        return np.clip([x / width, y / height, w / width, h / height], 0, 1)

    x, y, w, h = norm(item["bbox"])
    a, b, c, d = norm(subject["bbox"])
    u, v = x + w / 2, y + h / 2
    dx, dy = abs(a + c / 2 - u), abs(b + d / 2 - v)
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    item_tokens, subject_tokens = tokens(item["label"]), tokens(subject["label"])
    return [
        w,
        h,
        w * h,
        c,
        d,
        c * d,
        u,
        v,
        abs(u - 0.5),
        abs(v - 0.5),
        dx,
        dy,
        max(0, dx - (w + c) / 2),
        max(0, dy - (h + d) / 2),
        intersection / (w * h + 1e-9),
        intersection / (c * d + 1e-9),
        w * h / (w * h + c * d + 1e-9),
        float(w * h > 0),
        float(c * d > 0),
        float(item_tokens[:1] == subject_tokens[:1]),
        len(set(item_tokens) & set(subject_tokens))
        / (len(set(item_tokens) | set(subject_tokens)) + 1e-9),
    ]


def predictions(item):
    data = item["model_predictions"]
    votes, included, graded, features = [], [], [], []
    direct = {}
    for name in MODELS:
        pred = data.get(name, {})
        factors = [bool(pred.get("F" + str(i))) for i in range(1, 6)]
        rules = [bool(pred.get("E" + str(i))) for i in range(1, 4)]
        positive = pred.get("verdict") == "distractor"
        excluded = pred.get("verdict") == "excluded"
        features.extend([positive, excluded, *factors, *rules, bool(pred)])
        direct[name] = float(positive) if pred else 0.5
        votes.append(float(positive) if pred else np.nan)
        included.append(float(any(factors)) if pred else np.nan)
        graded.append(
            0.50 * positive + 0.35 * any(factors) + 0.15 * sum(factors) / 5 if pred else np.nan
        )
    for name in PROXIES:
        pred = data[name]
        vote = float(pred["verdict"] == "distractor")
        match = re.search(r"\((-?\d+\.\d+)", pred["reason"])
        features.extend([vote, float(match[1]) if match else 0.0])
        direct[name] = vote
    for name, values in [
        ("top3", votes[:3]),
        ("all7", votes),
        ("included", included[:3]),
        ("graded", graded[:3]),
        ("graded7", graded),
    ]:
        present = [x for x in values if np.isfinite(x)]
        direct[name] = sum(present) / len(present) if present else 0.5
    direct["uniform"] = 0.5
    return features, direct


def unique_photos(images):
    # Five pairs share 5–10 identical pixel boxes each. Every other pair shares zero.
    seen = set()
    chosen = []
    for image in sorted(images, key=lambda i: i["image_id"]):
        boxes = {
            tuple(o["bbox"])
            for case in image["cases"]
            for o in [case["target"], *case["candidates"]]
            if o["bbox"] and min(o["bbox"][2:]) > 3
        }
        if len(seen & boxes) < 2:
            chosen.append(image)
        seen.update(boxes)
    assert len(chosen) == 995
    return chosen


class Data:
    def __init__(self, images):
        rows = []
        photo, ids, head = [], [], []
        answers, geo, signals, salient = [], [], [], []
        direct = defaultdict(list)
        images = sorted(
            unique_photos(images),
            key=lambda i: sha256(("sadl-v1/" + i["image_id"]).encode()).digest(),
        )
        assert len({i["image_id"] for i in images}) == 995
        for j, image in enumerate(images):
            for case in image["cases"]:
                ids.append(case["case_id"])
                photo.append(j)
                head.append((tokens(case["target"]["label"]) or [""])[0])
                row = []
                for o in case["candidates"]:
                    row.append(len(answers))
                    pred, teacher = predictions(o)
                    signals.append(pred)
                    geo.append(geometry(image, case["target"], o))
                    for name, value in teacher.items():
                        direct[name].append(value)
                    # Gold fields only enter the outcome and consistency audit.
                    label = {"distractor": 1, "excluded": 2, "non-distractor": 0}[o["verdict"]]
                    assert (label == 1) == (
                        any(o["score_profile"].values())
                        and not any(o["exclusion_profile"].values())
                    )
                    answers.append(label)
                    salient.append(o["score_profile"]["saliency"])
                rows.append(row)
        assert len(set(ids)) == len(rows)
        self.photo = np.array(photo)
        self.head = np.array(head)
        self.grid = np.full((len(rows), max(map(len, rows))), -1, dtype=int)
        for i, row in enumerate(rows):
            self.grid[i, : len(row)] = row
        self.salient = np.array(salient, dtype=float)
        self.answers = np.array(answers)
        self.y = (self.answers == 1).astype(float)
        self.direct = {k: np.array(v) for k, v in direct.items()}
        self.geo = np.array(geo)
        self.signals = np.array(signals)
        self.x = np.column_stack([self.signals, self.geo])
        assert np.isfinite(self.x).all()
        # Each VLM contributes verdict D/E, F1–5, E1–3 and availability.
        top = self.signals[:, :33].reshape(-1, 3, 11)
        available = top[:, :, 10]
        assert available.any(axis=1).all()
        self.compact = top[:, :, :10].sum(axis=1) / available.sum(axis=1)[:, None]
        other_factor = top[:, :, 3:7].any(axis=2)
        usable = ~top[:, :, 7:10].any(axis=2) & available.astype(bool)
        self.fixed = (other_factor & usable).sum(axis=1) / available.sum(axis=1)
        self.pivotal = (~other_factor & usable).sum(axis=1) / available.sum(axis=1)

    def candidates(self, mask):
        idx = self.grid[mask]
        return idx[idx >= 0]


class Evaluation:
    def __init__(self, data, mask):
        self.photo = data.photo[mask]
        self.candidates = data.candidates(mask)
        # Remap the padded grid to row indices of predictions for the test pool only.
        grid = data.grid[mask]
        self.valid = grid >= 0
        self.index = np.full_like(grid, -1)
        self.index[self.valid] = np.arange(len(self.candidates))
        verdict = np.append(data.answers, -1)[grid]
        self.d = verdict == 1
        self.e = verdict == 2
        self.has = self.d.any(axis=1)
        self.nonempty = self.valid.any(axis=1)
        self.mixed = self.has & (self.valid & ~self.d).any(axis=1)
        self.counts = {
            "photos": len(set(self.photo)),
            "cases": len(grid),
            "candidates": len(self.candidates),
            "any_d": int(self.has.sum()),
            "mixed": int(self.mixed.sum()),
            "empty": int((~self.nonempty).sum()),
        }
        self.metric_masks = np.stack(
            [
                np.ones(len(grid), dtype=bool),
                self.has,
                ~self.has,
                np.ones(len(grid), dtype=bool),
                self.nonempty,
                np.ones(len(grid), dtype=bool),
                self.mixed,
                ~self.has & self.nonempty,
            ]
        )

    def evaluate(self, pred):
        assert np.isfinite(pred).all()
        p = np.append(np.clip(pred, 0, 1), 0)[self.index]
        none = (1 - p).prod(axis=1)
        best = p.max(axis=1)
        ties = self.valid & (np.abs(p - best[:, None]) < 1e-12)
        n = ties.sum(axis=1)
        forced = (ties & self.d).sum(axis=1) / np.maximum(n, 1)
        leave = np.where(none > best, 1.0, 0.0)
        tied = np.abs(none - best) < 1e-12
        leave[tied] = 1 / (n[tied] + 1)
        hit = (1 - leave) * forced + leave * ~self.has
        erase_e = (1 - leave) * (ties & self.e).sum(axis=1) / np.maximum(n, 1)
        brier = ((p - self.d) ** 2).sum(axis=1) / np.maximum(self.valid.sum(axis=1), 1)
        scores = np.stack([hit, forced, leave, erase_e, brier, leave, hit, leave])
        means = [float(v[m].mean()) if m.any() else None for v, m in zip(scores, self.metric_masks)]
        return means, hit, brier


def contrasts(scores, photo, pairs):
    # Paired two-way bootstrap over complete test photographs and training draws.
    rng = np.random.default_rng(403)
    _, groups = np.unique(photo, return_inverse=True)
    nphotos = groups.max() + 1
    photo_weights = rng.multinomial(nphotos, np.full(nphotos, 1 / nphotos), size=3000)
    denom = photo_weights @ np.bincount(groups)
    draw_weights = rng.multinomial(REPEATS, np.full(REPEATS, 1 / REPEATS), size=3000) / REPEATS
    results = {}
    for left, right in pairs:
        delta = np.array(scores[left]) - np.array(scores[right])
        sums = np.array([np.bincount(groups, weights=row, minlength=nphotos) for row in delta])
        boot = np.sum((photo_weights @ sums.T) * draw_weights, axis=1) / denom
        results[f"{left} minus {right}"] = [
            float(delta.mean()),
            *np.quantile(boot, [0.025, 0.975]).tolist(),
        ]
    return results


def tree():
    return HistGradientBoostingRegressor(
        max_iter=75,
        learning_rate=0.08,
        max_leaf_nodes=7,
        min_samples_leaf=20,
        l2_regularization=5,
        random_state=31,
    )


def experiment(data, transfer=False):
    train, test = data.photo < 500, data.photo >= 500
    if transfer:
        train &= np.isin(data.head, list(PEOPLE))
        test &= np.isin(data.head, list(OBJECTS))
    assert not set(data.photo[test]) & set(data.photo[train])
    pool = data.candidates(train)
    assert len(pool) >= max(BUDGETS)
    ev = Evaluation(data, test)
    index = ev.candidates
    means, hits, briers = defaultdict(list), defaultdict(list), defaultdict(list)

    def record(name, pred):
        m, h, b = ev.evaluate(pred)
        briers[name].append(b[ev.nonempty])
        means[name].append(m)
        hits[name].append(h)

    for name, p in data.direct.items():
        record(name, p[index])
    teachers = ["human", "top3", "GPT-4.1", "included", "graded", "graded7"]
    y = np.column_stack([data.y] + [data.direct[k] for k in teachers[1:]])
    hist = data.candidates(train & (data.photo < 350))
    fresh = data.candidates(train & (data.photo >= 350))
    # Exploratory compact calibration and one native factor judgment.
    prior = Ridge(alpha=len(pool) * 10 / 128).fit(data.x[pool], data.direct["top3"][pool])
    base = np.clip(prior.predict(data.x), 0, 1)
    record("base", base[index])
    # A deployment that retains only open models cannot see the proprietary teacher votes.
    open_features = data.x[:, 33:]
    open_prior = Ridge(alpha=10).fit(open_features[pool], data.direct["top3"][pool])
    record("open_base", open_prior.predict(open_features[index]))
    compact = data.compact
    f1 = compact[:, 2]
    f1_brier = defaultdict(list)

    def record_saliency(name, salience):
        p = np.clip(salience, 0, 1)
        record(name, data.fixed[index] + data.pivotal[index] * p)
        f1_brier[name].append(float(np.mean((p - data.salient[index]) ** 2)))

    record_saliency("factor_vote", f1[index])
    for seed in range(REPEATS):
        rng = np.random.default_rng(seed)
        ordered = rng.permutation(pool)
        for n in BUDGETS:
            take = ordered[:n]
            scores = Ridge(alpha=10).fit(data.x[take], y[take]).predict(data.x[index])
            if n in (128, 2048):
                open_predictions = (
                    Ridge(alpha=10)
                    .fit(open_features[take], y[take, :2])
                    .predict(open_features[index])
                )
                record(f"open_human_{n}", open_predictions[:, 0])
                record(f"open_synthetic_{n}", open_predictions[:, 1])
            for j, k in enumerate(teachers):
                record(f"{k}_{n}", scores[:, j])
        take = ordered[:128]
        record("offset_only", base[index] + (data.y[take] - base[take]).mean())
        for name, labels, factor in [
            ("human", data.y, data.salient),
            ("synthetic", data.direct["top3"], f1),
        ]:
            outcomes = np.column_stack([labels[take], labels[take] - base[take], factor[take]])
            prediction = Ridge(alpha=10).fit(compact[take], outcomes).predict(compact[index])
            record("compact_" + name, prediction[:, 0])
            record("anchored_" + name, base[index] + prediction[:, 1])
            record_saliency("factor_" + name, prediction[:, 2])
        for name, x in [("geometry", data.geo), ("signals", data.signals)]:
            record(name + "_128", Ridge(alpha=10).fit(x[take], data.y[take]).predict(x[index]))
        if not transfer:
            old = rng.choice(hist, 2048, replace=False)
            new = rng.choice(fresh, 128, replace=False)
            for family in ["ridge", "tree"]:
                model = Ridge(alpha=10) if family == "ridge" else tree()
                model.fit(data.x[old], data.y[old])
                record(family + "_history", model.predict(data.x[index]))
                additional = {
                    "human": data.y[new],
                    "synthetic": data.direct["graded"][new],
                    "self": np.clip(model.predict(data.x[new]), 0, 1),
                }
                for k, ys in additional.items():
                    model.fit(data.x[np.r_[old, new]], np.r_[data.y[old], ys])
                    record(family + "_plus_" + k, model.predict(data.x[index]))
    table = {}
    for name, values in means.items():
        avg = np.mean(np.array(values, dtype=float), axis=0)
        table[name] = {k: float(v) if np.isfinite(v) else None for k, v in zip(METRICS, avg)}
        table[name]["draw_sd"] = float(np.std(np.array(hits[name]).mean(axis=1)))
    pairs = [
        ("human_128", k)
        for k in list(data.direct)
        + [k + "_128" for k in teachers[1:]]
        + ["geometry_128", "signals_128"]
    ]
    if not transfer:
        pairs += [
            (family + "_plus_human", family + k)
            for family in ["ridge", "tree"]
            for k in ["_history", "_plus_synthetic", "_plus_self"]
        ]
    pairs += [
        ("compact_human", "compact_synthetic"),
        ("anchored_human", "anchored_synthetic"),
        ("factor_human", "factor_synthetic"),
        ("factor_human", "factor_vote"),
    ]
    pairs += [
        (name, "base")
        for name in ["compact_human", "anchored_human", "factor_human", "human_128", "human_2048"]
    ]
    pairs += [("human_" + str(n), "top3_" + str(n)) for n in BUDGETS if n != 128]
    for n in (128, 2048):
        pairs.extend([(f"open_human_{n}", f"open_synthetic_{n}"), (f"open_human_{n}", "open_base")])
    brier_pairs = [
        ("anchored_human", "offset_only"),
        ("human_128", "top3_128"),
        ("anchored_human", "base"),
        ("compact_human", "base"),
        ("human_2048", "base"),
    ]
    return {
        "brier_contrasts": contrasts(briers, ev.photo[ev.nonempty], brier_pairs),
        "f1_saliency_brier": {k: float(np.mean(v)) for k, v in f1_brier.items()},
        "train": {
            "photos": len(set(data.photo[train])),
            "cases": int(train.sum()),
            "candidates": len(pool),
        },
        "test": ev.counts,
        "metrics": table,
        "contrasts": contrasts(hits, ev.photo, pairs),
    }


def main(source):
    data = Data(read_source(source))
    report = {
        "counts": dict(Counter(map(str, data.answers))),
        "photo": experiment(data),
        "transfer": experiment(data, True),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
