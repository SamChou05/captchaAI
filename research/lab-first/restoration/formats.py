"""Compare partial human rankings for best-of-four photo restoration selection."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import ROOT, A, B, load
from observers import predictions, report

FORMATS = ("binary", "favorite", "ordered_two", "full")
STEPS = {"binary": 1, "favorite": 1, "ordered_two": 2, "full": 3}
EYE = np.eye(4)


def read():
    d = load()
    # Reconstruct centered item scores from the first three contrasts (A-B, A-C, A-D).
    features = d["feat"]
    x = np.concatenate([np.zeros_like(features[:, :1]), -features[:, :3]], axis=1)
    x -= x.mean(1, keepdims=True)
    assert np.allclose(x[:, A] - x[:, B], features)
    pair = d["best"].argmax(1)
    finalists = np.column_stack([A[pair], B[pair]])
    pairs = predictions(d)
    assert (np.abs(pairs) == 1).all()
    binary = (EYE[A[pair]] - EYE[B[pair]]) * pairs[:, None]
    with (HERE / "joint-readers/choices.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["group"]) for r in rows] == list(range(1, 201))
    favorite = EYE[["ABCD".index(r["choice"]) for r in rows]]
    x = np.concatenate([x, binary[:, :, None], favorite[:, :, None]], axis=2)
    # At most one tied pair in a ranking. Both tie orders have equal probability.
    r = d["ranks"]
    assert ((r[:, :, A] == r[:, :, B]).sum(2) <= 1).all()
    left = np.argsort(r, kind="stable")
    right = 3 - np.argsort(r[:, :, ::-1], kind="stable")
    variants = np.stack([right, left], axis=2)
    human = EYE[variants[:, :, :, 0]].mean(2)
    second = (human.sum(1, keepdims=True) - human) / 2
    target = np.repeat(second, 2, axis=1)
    q = variants.reshape(200, 6, 4)
    close = np.zeros(200, dtype=bool)
    close[np.argsort(abs(features[d["best"], 0]), kind="stable")[:50]] = True
    subsets = {
        "all": np.ones(200, dtype=bool),
        "generated": ~d["pristine"],
        "closest": close,
    }
    return {
        "x": x,
        "scores": d["score"],
        "query": q,
        "finalists": finalists,
        "target": target,
        "human": human,
        "fold": d["fold"],
        "subsets": subsets,
        "binary": binary,
        "favorite": favorite,
        "gap": abs(features[d["best"], 0]),
    }


def softmax(logit):
    p = np.exp(logit - logit.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def fit(x, y, n, eligible=None):
    """Conditional-logit coefficients. Source weight one, penalty one."""
    dim = x.shape[-1]
    x = x.reshape(-1, 4, dim)
    x = x - x.mean(axis=1, keepdims=True)
    y = y.reshape(-1, 4)
    scale = np.maximum(np.sqrt((x * x).mean(axis=(0, 1))), 1e-6)
    z = x / scale
    flat = z.reshape(-1, dim)
    offset = 0 if eligible is None else np.where(eligible.reshape(-1, 4), 0, -np.inf)
    w = np.zeros(dim)
    penalty = len(y) / n
    for _ in range(25):
        p = softmax(z @ w + offset)
        grad = flat.T @ (p - y).ravel() + penalty * w
        mu = (p[:, None, :] @ z)[:, 0, :]
        h = flat.T @ (p.reshape(-1, 1) * flat) - mu.T @ mu + penalty * np.eye(dim)
        step = np.linalg.solve(h, grad)
        w -= step
        if abs(step).max() < 1e-8:
            break
    else:
        raise ValueError("Conditional logit did not converge")
    return w / scale


def score(p, y):
    choice = p == p.max(axis=-1, keepdims=True)
    acc = (choice * y).sum(-1) / choice.sum(-1)
    brier = 1 + (p * p - 2 * p * y).sum(-1)
    return np.stack([acc, brier], axis=-1)


def choose_finalist(ranking, finalists):
    # Ranking holds original candidate indices sorted from best to worst.
    a, b = finalists.T
    positions = np.argsort(ranking, axis=1)
    row = np.arange(len(ranking))
    return np.where(positions[row, a] < positions[row, b], a, b)


def same_design(d):
    q = d["query"]
    best = choose_finalist(
        q.reshape(-1, 4), np.repeat(d["finalists"], 6, axis=0)
    ).reshape(200, 6)
    allowed = EYE[d["finalists"]].sum(1)
    favorite = EYE[q[:, :, 0]]
    # Ordered position indicators form nested designs for the three four-way formats.
    position = EYE[q[:, :, :3]].transpose(0, 1, 3, 2)
    answers = {
        "binary": (2 * EYE[best] - allowed[:, None, :])[..., None],
        "favorite": position[:, :, :, :1],
        "ordered_two": position[:, :, :, :2],
        "full": position,
    }
    target = d["target"]
    top = d["scores"] == d["scores"].max(1, keepdims=True)
    direct = {
        "human_binary": EYE[best],
        "human_favorite": favorite,
        "specialist": (top / top.sum(1, keepdims=True))[:, None, :],
        "codex_binary": (d["binary"] == 1)[:, None, :].astype(float),
    }
    direct["codex_favorite"] = d["favorite"][:, None, :]
    raw = {k: score(v, target).mean(1) for k, v in direct.items()}
    x = np.broadcast_to(d["x"][:, None, :, :], (200, 6, *d["x"].shape[1:]))
    designs = {"metrics": x[:, :, :, :7]}
    designs["prior_without_favorite"] = x[:, :, :, :8]
    designs["specialist_and_codex"] = x[:, :, :, [0, 7, 8]]
    for name, v in [("fusion", x), ("specialist_only", x[:, :, :, :1])]:
        designs[name] = v
        designs.update(
            {
                name + "+" + form: np.concatenate([v, a], axis=-1)
                for form, a in answers.items()
            }
        )
    return raw, designs


def cross_fit(d, designs, indices=None):
    idx = np.arange(200) if indices is None else indices
    results = {name: np.zeros((200, 2)) for name in designs}
    for fold in range(5):
        tr = idx[d["fold"][idx] != fold]
        test = d["fold"] == fold
        for name, z in designs.items():
            w = fit(z[tr], d["target"][tr], len(tr))
            val = score(softmax(z[test] @ w), d["target"][test])
            results[name][test] = val.mean(1)
    return results


def observed_choices(form, ranking, finalists):
    if form == "binary":
        winner = choose_finalist(ranking, finalists)
        return EYE[winner][:, None, :], EYE[finalists].sum(1)[:, None, :] > 0
    chosen = EYE[ranking[:, : STEPS[form]]]
    return chosen, (np.cumsum(chosen, axis=1) - chosen) == 0


def examples(d, group, reviewer, noise):
    # Draw one qualified rater per photo, with strict ordering among exact ties randomized.
    model = np.lexsort((noise, -d["scores"][group]), axis=1)
    human = d["query"][group, reviewer]
    finals = d["finalists"][group]
    for who, ranking in [("human", human), ("specialist", model)]:
        for form in FORMATS:
            y, mask = observed_choices(form, ranking, finals)
            yield who, form, y, mask
    yield (
        "codex",
        "binary",
        (d["binary"][group] == 1)[:, None, :],
        (d["binary"][group] != 0)[:, None, :],
    )
    y = d["favorite"][group, None, :]
    yield "codex", "favorite", y, np.ones_like(y, dtype=bool)


def transfer(d, draws=100):
    rng = np.random.default_rng(947)
    store = defaultdict(lambda: np.zeros((draws, 200, 2)))
    x = d["x"]
    y = d["human"].mean(1)
    for fold in range(5):
        test = d["fold"] == fold
        training = np.flatnonzero(~test)
        for draw in range(draws):
            groups = rng.choice(training, 64, replace=False)
            reader = rng.integers(6, size=64)
            noise = rng.random((64, 4))
            for name, form, answer, mask in examples(d, groups, reader, noise):
                assert (answer * mask == answer).all()
                for n in sorted({64, 64 // STEPS[form]}):
                    key = f"{name}_{form}_{n}"
                    z = np.repeat(x[groups[:n], None, :, :], STEPS[form], axis=1)
                    w = fit(z, answer[:n], n, mask[:n])
                    store[key][draw, test] = score(softmax(x[test] @ w), y[test])
    return {k: v.mean(0) for k, v in store.items()}, {
        k: v.mean(1).std(0).tolist() for k, v in store.items()
    }


def same_report(d, comparisons, reps=1000):
    """Paired source bootstrap with refits of each calibrator and a fresh closest-50 cutoff."""
    raw, designs = same_design(d)
    all_scores = raw | cross_fit(d, designs)
    results = {k: report(all_scores, keep, []) for k, keep in d["subsets"].items()}
    needed = {k for pair in comparisons for k in pair}
    designs = {k: z for k, z in designs.items() if k in needed}
    rng = np.random.default_rng(36181)
    draws = {k: np.empty((reps, len(comparisons), 2)) for k in d["subsets"]}
    for b in range(reps):
        indices = rng.integers(200, size=200)
        pred = cross_fit(d, designs, indices)
        samples = {
            "all": indices,
            "generated": indices[d["subsets"]["generated"][indices]],
            "closest": indices[np.argsort(d["gap"][indices], kind="stable")[:50]],
        }
        diffs = np.stack(
            [pred[after] - pred[before] for before, after in comparisons], axis=1
        )
        for k, idx in samples.items():
            draws[k][b] = diffs[idx].mean(0) * [100, -1]
    for k, values in draws.items():
        ci = np.quantile(values, [0.025, 0.975], axis=0)
        for i, (old, new) in enumerate(comparisons):
            metrics = results[k]["metrics"]
            point = (np.array(metrics[new]) - metrics[old]) * [100, -1]
            results[k]["changes"][old + " to " + new] = np.column_stack(
                [point, ci[:, i].T]
            ).tolist()
    return results, raw["specialist"]


def shortlist(d):
    winner = d["query"][:, :, 0]
    shortlist = choose_finalist(
        d["query"].reshape(-1, 4), np.repeat(d["finalists"], 6, axis=0)
    ).reshape(200, 6)
    outside = winner != shortlist
    return {
        "outside_fraction": outside.mean(),
        "favorite_support": (EYE[winner] * d["target"]).sum(2)[outside].mean(),
        "binary_support": (EYE[shortlist] * d["target"]).sum(2)[outside].mean(),
    }


def main():
    d = read()
    changes = [("fusion", "fusion+" + name) for name in FORMATS]
    changes += [
        ("fusion+" + a, "fusion+" + b)
        for a, b in [
            ("binary", "favorite"),
            ("favorite", "ordered_two"),
            ("favorite", "full"),
            ("ordered_two", "full"),
        ]
    ]
    changes += [("specialist_only", "specialist_only+favorite")]
    within, specialist = same_report(d, changes)
    learned, spread = transfer(d)
    learned["specialist"] = specialist
    changes = []
    for form in FORMATS:
        name = "human_" + form + "_64"
        changes += [("specialist", name), ("specialist_" + form + "_64", name)]
        if form != "favorite":
            changes.append(("human_favorite_64", name))
        if STEPS[form] > 1:
            changes.append(
                ("human_favorite_64", "human_" + form + "_" + str(64 // STEPS[form]))
            )
    outside = {k: report(learned, keep, changes) for k, keep in d["subsets"].items()}
    out = {
        "metrics": ["match_rate", "brier"],
        "changes": ["match_gain_pp", "brier_reduction"],
        "outside_shortlist": shortlist(d),
        "same_photo": within,
        "new_photos": outside,
        "training_draw_sd": spread,
    }
    (ROOT / "format-results.json").write_text(json.dumps(out, indent=2) + "\n")
    for item in [within, outside]:
        for group, record in item.items():
            print(
                group, {k: round(100 * v[0], 2) for k, v in record["metrics"].items()}
            )


if __name__ == "__main__":
    main()
