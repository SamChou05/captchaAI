"""Replay repeated A/B crop choices and independent reference rectangles."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

BACKBONES = ("mobilenetv2", "shufflenetv2", "vgg16")


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return {r["key"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def merge():
    fine = lines("fine.jsonl")
    vlm = lines("vlm.jsonl")
    out = []
    for position, (key, row) in enumerate(lines("gaic.jsonl").items()):
        more = {}
        for i in row["selected"]:
            tag = f"{key}-{i}"
            extra = {"fine": fine[tag]["fine"]}
            if position < 128:
                extra["qwen"] = vlm[tag]["qwen"]
            more[i] = extra
        out.append(json.dumps(row | {"more": more}, separators=(",", ":")))
    Path("scores.jsonl.gz").write_bytes(gzip.compress(("\n".join(out) + "\n").encode(), mtime=0))


def iou(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    inter = max(0, min(x + w, xx + ww) - max(x, xx)) * max(0, min(y + h, yy + hh) - max(y, yy))
    return inter / (w * h + ww * hh - inter)


def geometry(box, size):
    x, y, w, h = box
    iw, ih = size
    dx = (x + w / 2) / iw - 0.5
    dy = (y + h / 2) / ih - 0.5
    return [
        w * h / (iw * ih),
        dx,
        dy,
        abs(dx),
        abs(dy),
        dx**2 + dy**2,
        x == 0,
        y == 0,
        x + w == iw,
        y + h == ih,
    ]


def read_data(full=False):
    ref = {
        str(x["flickr_photo_id"]): x["crop"] for x in read("fc_train.json") + read("fc_test.json")
    }
    native = {str(x["flickr_photo_id"]): x["crops"] for x in read("fcdata.json")}
    with gzip.open("scores.jsonl.gz", "rt") as f:
        pred = list(map(json.loads, f))
    ids = Path("ids.txt").read_text().splitlines()
    assert [r["key"] for r in pred] == ids and len(set(ids)) == 400
    features = []
    refs = []
    votes = []
    groups = []
    chosen = []
    for idx, row in enumerate(pred):
        photo = row["key"]
        candidates = native[photo]
        pool = [s[t] for s in candidates for t in ("crop_0", "crop_1")]
        recommended = [pool[np.array(row[m]).argmax()] for m in BACKBONES]
        for index in range(10) if full else row["selected"]:
            pair = candidates[index]
            boxes = [pair["crop_0"], pair["crop_1"]]
            extra = {} if full else row["more"][str(index)]
            scores = [row[m][index] for m in BACKBONES] + [extra.get("fine", [0.0, 0.0])]
            other = [geometry(b, row["size"]) + [iou(b, t) for t in recommended] for b in boxes]
            d = np.r_[np.diff(scores, axis=1).flatten(), np.subtract(other[1], other[0])]
            q = np.nan
            if "qwen" in extra:
                lr, rl = np.array(extra["qwen"])
                q = (lr[1] - lr[0] + rl[0] - rl[1]) / 2
            features.append(np.r_[d, q])
            groups.append(idx)
            refs.append([iou(b, ref[photo]) for b in boxes])
            assert pair["vote_for_0"] + pair["vote_for_1"] == 5
            votes.append(pair["vote_for_1"])
            chosen.append((index == row["competitive"], index == row["random"]))
    return tuple(map(np.array, (features, refs, votes, groups, chosen)))


def folds(groups):
    unique = np.unique(groups)
    for _, ix in KFold(5, shuffle=True, random_state=36).split(unique):
        test = np.isin(groups, unique[ix])
        yield np.flatnonzero(~test), np.flatnonzero(test)


def logistic(x, y, weight=None, bias=False):
    if weight is None:
        weight = np.ones(len(y))
    model = LogisticRegression(C=0.1, fit_intercept=bias)
    model.fit(
        np.vstack([x, x]),
        np.repeat([0, 1], len(y)),
        sample_weight=np.r_[weight * (1 - y), weight * y],
    )
    return model


def train(x, y, weights, method):
    if method == "tree":
        model = HistGradientBoostingRegressor(
            max_iter=70, max_leaf_nodes=5, learning_rate=0.06, l2_regularization=3, random_state=5
        )
        return model.fit(x, y, sample_weight=weights).predict
    if method == "iou":
        model = Ridge(alpha=20, fit_intercept=False).fit(x, y, sample_weight=weights)
        return lambda z: model.predict(z) + 0.5
    classifier = logistic(x, y, weights, bias=method == "slot")
    return lambda z: classifier.predict_proba(z)[:, 1]


def targets(n):
    return np.c_[1 - n / 5, n / 5], ((n[:, None] - np.arange(2)) / 4).clip(0, 1)


def predict(x, n, refs, groups, method):
    weights, y = targets(n)
    if method == "iou":
        y = np.broadcast_to((refs[:, 1] - refs[:, 0])[:, None], weights.shape)
    avg = (weights * y).sum(axis=1)
    auto, assisted = np.zeros_like(weights), np.zeros_like(weights)
    for a, b in folds(groups):
        z = StandardScaler(with_mean=False).fit(x[a]).transform(x).clip(-5, 5)
        fn = train(z[a], avg[a], None, method)
        auto[b] = fn(z[b])[:, None]
        vote = np.broadcast_to([-1.0, 1], (len(x), 2))
        augmented = np.concatenate((np.repeat(z[:, None], 2, axis=1), vote[:, :, None]), axis=2)
        width = augmented.shape[-1]
        fn = train(augmented[a].reshape(-1, width), y[a].flatten(), weights[a].flatten(), method)
        assisted[b] = fn(augmented[b].reshape(-1, width)).reshape(-1, 2)
    return auto, assisted


def outcome(scores, n, refs):
    w, y = targets(n)
    scores = np.clip(scores, 0, 1)
    pick = (scores > 0.5) + 0.5 * (scores == 0.5)
    agree = y * pick + (1 - y) * (1 - pick)
    ref_best = (refs[:, 1] > refs[:, 0]).astype(float) + 0.5 * (refs[:, 1] == refs[:, 0])
    return np.stack(
        [
            (w * agree).sum(axis=1),
            (w * (y * (1 - scores) ** 2 + (1 - y) * scores**2)).sum(axis=1),
            (w * (pick * refs[:, 1, None] + (1 - pick) * refs[:, 0, None])).sum(axis=1),
            (w * (pick * ref_best[:, None] + (1 - pick) * (1 - ref_best[:, None]))).sum(axis=1),
        ],
        axis=1,
    )


METRICS = ["viewer_agreement", "brier", "selected_iou", "nearer_to_reference"]


def average(x):
    return dict(zip(METRICS, x.mean(axis=0)))


def compare(plus, base):
    # Every reported subset includes at most one trial per source photo.
    diff = plus - base
    n = len(diff)
    picks = np.random.default_rng(47).integers(n, size=(5000, n))
    means = np.stack([x[picks].mean(axis=1) for x in diff.T], axis=1)
    return dict(
        zip(
            METRICS,
            np.vstack((diff.mean(axis=0), np.quantile(means, [0.025, 0.975], axis=0))).T.tolist(),
        )
    )


def simple(scores):
    return np.where(scores == 0, 0.5, scores > 0)[:, None]


def direct(x, refs, n, groups, chosen):
    raw = {
        "human": np.tile([0.0, 1.0], (len(n), 1)),
        "larger": simple(x[:, 4]),
        "always_1": np.ones((len(x), 1)),
        "gaic": simple(x[:, :3].mean(axis=1)),
        "fgaesq": simple(x[:, 3]),
        "expert_iou": simple(refs[:, 1] - refs[:, 0]),
    }
    if x.shape[1] == 18:
        raw["qwen"] = simple(x[:, -1])
    conditions = [
        ("competitive", chosen[:, 0]),
        ("random", chosen[:, 1]),
        ("competitive_equal_area", chosen[:, 0] & (x[:, 4] == 0)),
        (
            "competitive_specialist_disagreement",
            chosen[:, 0] & (x[:, 3] * x[:, :3].mean(axis=1) < 0),
        ),
    ]
    models = {}
    for method in ["linear", "slot", "tree", "specialists", "iou"]:
        v = x[:, :4] if method == "specialists" else x
        models[method] = predict(v, n, refs, groups, method=method)
    output = {}
    for name, mask in conditions:
        assert len(set(groups[mask])) == mask.sum()
        report = {
            "photos": int(mask.sum()),
            "votes_for_1": np.bincount(n[mask], minlength=6).tolist(),
            "raw": {k: average(outcome(v, n, refs)[mask]) for k, v in raw.items()},
        }
        for key, preds in models.items():
            a, b = [outcome(s, n, refs)[mask] for s in preds]
            report[key] = {"auto": average(a), "with_one": average(b), "delta": compare(b, a)}
        output[name] = report
    return output


def sparse(x, refs, n, groups):
    splits = list(folds(groups))
    out = {}
    for history, budget in [(0, 32), (0, 128), (0, 256), (64, 128), (64, 256)]:
        scores = {
            key: np.zeros((len(n), 4))
            for key in ("human", "prior", "hard", "soft", "five_votes", "shrunk")
        }
        for seed in range(20):
            rng = np.random.default_rng(seed)
            for train_ix, test in splits:
                avail = rng.permutation(train_ix)
                old = avail[:history]
                new = avail[history : history + budget]
                assert len(new) == budget
                z = StandardScaler(with_mean=False).fit(x[train_ix]).transform(x).clip(-5, 5)
                if history:
                    base = logistic(z[old], n[old] / 5, np.full(history, 5.0)).predict_proba(z)[
                        :, 1
                    ]
                else:
                    base = expit((z[:, :3].mean(axis=1) + z[:, 3]) / 2)
                pick = rng.binomial(1, n[new] / 5)
                scores["prior"][test] += outcome(base[test, None], n[test], refs[test]) / 20
                weights = np.r_[np.full(history, 5.0), np.ones(budget)]
                for t, y in [
                    ("human", pick),
                    ("shrunk", 0.75 * base[new] + 0.25 * pick),
                    ("hard", (base[new] > 0.5).astype(float)),
                    ("soft", base[new]),
                    ("five_votes", n[new] / 5),
                ]:
                    model = logistic(z[np.r_[old, new]], np.r_[n[old] / 5, y], weights)
                    p = model.predict_proba(z[test])[:, 1, None]
                    scores[t][test] += outcome(p, n[test], refs[test]) / 20
        out[f"history{history}_budget{budget}"] = {
            "scores": {k: average(v) for k, v in scores.items()},
            "shrunk_vs_soft": compare(scores["shrunk"], scores["soft"]),
            "human_vs": {k: compare(scores["human"], v) for k, v in scores.items() if k != "human"},
        }
    return out


def all_pairs():
    x, refs, n, groups, _ = read_data(full=True)
    x = np.delete(x, [3, 17], axis=1)
    assert np.array_equal(groups, np.repeat(np.arange(400), 10))
    values = predict(x, n, refs, groups, "linear")
    prior, assisted = [outcome(s, n, refs).reshape(400, 10, 4).mean(axis=1) for s in values]
    return {
        "auto": average(prior),
        "with_one": average(assisted),
        "delta": compare(assisted, prior),
    }


def verifiable(x, refs, n, groups, competitive):
    auto, _ = predict(x, n, refs, groups, "linear")
    geo, _ = predict(x, n, refs, groups, "iou")
    # Infer a key from the other four votes, with no contribution from the tested donor.
    w, p = targets(n)
    w *= ((p == 0) | (p == 1)) & competitive[:, None]
    human = np.broadcast_to([0, 1], w.shape)
    agreement = {
        k: float((w * (v == p)).sum() / w.sum())
        for k, v in [("human", human), ("selector", auto > 0.5)]
    }
    signed = refs[:, 1] - refs[:, 0]
    clear = (abs(signed) >= 0.2) & competitive
    geometry = {
        k: float(outcome(scores, n, refs)[clear, 3].mean())
        for k, scores in [("human", human), ("selector", geo)]
    }
    return {
        "unanimous_other_four": agreement,
        "eligible_donor_trials": round(5 * w.sum()),
        "reference_gap_at_least_0.2": geometry,
        "reference_gap_photos": int(clear.sum()),
    }


def run():
    x, r, n, g, c = read_data()
    out = {"all": direct(x[:, :-1], r, n, g, c)}
    out["all_4000"] = all_pairs()
    out["verification"] = verifiable(x[:, :-1], r, n, g, c[:, 0])
    q = np.isfinite(x[:, -1])
    if q.any():
        out["vlm_subset"] = direct(x[q], r[q], n[q], g[q], c[q])
    s = c[:, 0]
    out["sparse"] = sparse(x[s, :-1], r[s], n[s], g[s])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        merge()
    run()
