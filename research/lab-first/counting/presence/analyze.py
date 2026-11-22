"""Score blinded predictions against two-person keys and independent counts."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample import HERE, ROOT, create

GENERATORS = ["dalle_3", "imagen_c"]


def read(filename):
    return [json.loads(x) for x in (ROOT / filename).read_text().splitlines()]


def freeze(path):
    # Reuse the recorded subjective read when rerunning the local models.
    with np.load(HERE / "scores.npz") as archive:
        codex = dict(zip(archive["ids"], archive["codex_strict"], strict=True))
    data = defaultdict(list)
    for g in GENERATORS:
        items = read(g + "_manifest.jsonl")
        ids = [r["id"] for r in items]
        assert len(set(ids)) == len(ids)
        for k in ("qwen", "qwen_binary", "gemma_binary", "ground"):
            rs = read(f"{k}_{g}.jsonl")
            d = {r["id"]: r for r in rs}
            assert len(rs) == len(ids) and set(ids) == set(d)
            cols = [x for x in rs[0] if x != "id" and not x.startswith("mass_")]
            for col in cols:
                a = np.array([d[i][col] for i in ids], dtype="float32")
                if k != "ground":
                    assert np.allclose(a.sum(-1), 1.0)
                name = (
                    k + "_" + col
                    if col != "binary"
                    else k.replace("_binary", "_presence")
                )
                data[name].append(a)
        data["codex_strict"].append(np.array([codex[i] for i in ids]))
        data["ids"].append(np.array(ids))
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in data.items()})


def predictions(path, items):
    ids = [r["id"] for r in items]
    counts = {}
    signals = {}
    pos_counts = {}
    with np.load(path) as pred:
        assert np.array_equal(ids, pred["ids"])
        for name in pred.files:
            if name == "ids":
                continue
            x = pred[name].astype(float)
            if name == "codex_strict":
                counts[name] = x
                signals[name] = (x == 0).astype(float)
            elif name.startswith("ground"):
                signals[name] = -x
            elif name.endswith("_presence"):
                signals[name] = np.log(x[:, 0].clip(1e-14)) - np.log(
                    x[:, 1].clip(1e-14)
                )
                counts[name] = np.where(
                    x[:, 0] > x[:, 1], 0, pred["qwen_ordinary"][:, 1:].argmax(1) + 1
                )
            else:
                counts[name] = x.argmax(1)
                pos_counts[name] = x[:, 1:].argmax(1) + 1
                # Compare zero mass with the highest single positive count.
                signals[name] = np.log(x[:, 0].clip(1e-14)) - np.log(
                    x[:, 1:].max(axis=1).clip(1e-14)
                )
    return counts, signals, pos_counts


def matched_split(items):
    dataset = np.array([r["gen"] for r in items])
    pairs = np.array([r["matching"] or "" for r in items])
    noun = np.array([r["noun"] for r in items])
    for name in np.unique(pairs[pairs != ""]):
        ab = np.flatnonzero(pairs == name)
        assert len(ab) == 2
        a, b = [items[i] for i in ab]
        assert (
            a["index"] == b["index"]
            and a["qid"] == b["qid"]
            and a["image"] != b["image"]
        )
        assert (a["key"] == 0) != (b["key"] == 0)
    return dataset, pairs, noun


def fit_logistic(x, y):
    w = np.zeros(x.shape[1])
    penalty = 3 * np.eye(len(w))
    for _ in range(10):
        p = expit(x @ w)
        w -= np.linalg.solve(
            x.T @ (x * (p * (1 - p))[:, None]) + penalty,
            x.T @ (p - y) + penalty @ w,
        )
    return w


def calibrate(scores, counts, pos, items):
    dataset, pairs, noun = matched_split(items)
    zero = np.array([r["key"] == 0 for r in items])
    mean = np.empty(len(items))
    keys = list(scores)
    for k in keys:
        x = scores[k]
        for term in np.unique(noun):
            test = noun == term
            train = (pairs != "") & (dataset == "dalle_3") & ~test
            # Balanced data. Optimize a scalar threshold on the other nouns only.
            v = np.unique(x[train])
            grid = np.r_[v[0] - 1, (v[:-1] + v[1:]) * 0.5, v[-1] + 1]
            acc = np.mean((x[train, None] >= grid) == zero[train, None], axis=0)
            thresholds = grid[acc == acc.max()]
            mean[test] = thresholds[len(thresholds) // 2]
        counts[k + "_adjusted"] = np.where(
            x >= mean, 0, pos.get(k, pos["qwen_ordinary"])
        )
    # Logistic ensemble of continuous absence scores. Integer positive count
    # from the fixed Qwen prompt; primary purpose of the model is presence.
    x = np.stack(list(scores.values()), axis=1)
    votes = 2.0 * (np.array([r["answers"] for r in items]) == 0) - 1
    with_human = np.empty_like(votes)
    for term in np.unique(noun):
        test = noun == term
        train = (pairs != "") & (dataset == "dalle_3") & ~test
        norm = (x - x[train].mean(0)) / x[train].std(0).clip(0.005)
        norm = np.column_stack([np.ones(len(x)), norm])
        w = fit_logistic(norm[train], zero[train])
        mean[test] = norm[test] @ w
        # First independent voter per training case. On held-out cases, take
        # one voter at a time and average outcomes over all three choices.
        x_vote = np.column_stack([norm[train], votes[train, 0]])
        w = fit_logistic(x_vote, zero[train])
        with_human[test] = (norm[test] @ w[:-1])[:, None] + votes[test] * w[-1]
    scores["combined"] = mean.copy()
    counts["combined"] = np.where(mean >= 0, 0, pos["qwen_ordinary"])
    return expit(with_human)


def measures(keys, people, guess=None):
    if guess is None:
        a = people
        contrast = np.roll(people, 1, axis=1)
    else:
        a = guess[:, None]
        contrast = people
    return {
        "presence": ((keys[:, None] == 0) == (a == 0)).mean(1),
        "exact": (keys[:, None] == a).mean(1),
        "peer_presence": ((contrast == 0) == (a == 0)).mean(1),
        "peer_exact": (contrast == a).mean(1),
    }


def ci(dif, nouns):
    _, rev = np.unique(nouns, return_inverse=True)
    n = rev.max() + 1
    weights = np.random.default_rng(792644).multinomial(n, np.ones(n) / n, 5000)
    boot = weights @ np.bincount(rev, weights=dif) / (weights @ np.bincount(rev))
    return (100 * np.r_[dif.mean(), np.quantile(boot, [0.025, 0.975])]).tolist()


def report(mask, values, key, noun, w=None, contrasts=True):
    z = mask & (key == 0)
    b = mask & (key > 0)
    weights = w[mask] if w is not None else None
    res = {
        "n": int(mask.sum()),
        "nouns": len(set(noun[mask])),
        "items_zero": int(z.sum()),
        "metrics": {},
        "comparisons": {},
    }
    for name, v in values.items():
        out = {k: np.average(x[mask], weights=weights) for k, x in v.items()}
        out.update(
            zero_recall=v["presence"][z].mean(),
            false_zero=1 - v["presence"][b].mean(),
            pos_exact=v["exact"][b].mean(),
        )
        res["metrics"][name] = out
    if not contrasts:
        return res
    comparisons = [
        ("qwen_strict", "qwen_ordinary"),
        ("qwen_zero", "qwen_ordinary"),
        ("qwen_presence", "qwen_ordinary"),
        ("qwen_ordinary_adjusted", "qwen_ordinary"),
    ]
    comparisons += [
        ("human", m)
        for m in (
            "codex_strict",
            "qwen_strict",
            "qwen_ordinary",
            "qwen_presence",
            "gemma_presence",
            "gemma_presence_adjusted",
            "combined",
        )
    ]
    for left, right in comparisons:
        if left not in values or right not in values:
            continue
        out = {}
        for k in values[left]:
            diff = values[left][k] - values[right][k]
            out[k] = ci(diff[mask], noun[mask])
        diff = values[left]["presence"] - values[right]["presence"]
        out["zero_recall"] = ci(diff[z], noun[z])
        res["comparisons"][left + " minus " + right] = out
    return res


def crossed_ci(difference, nouns, raters):
    # Resample empirical noun families and non-key worker IDs independently.
    _, n = np.unique(np.repeat(nouns, 3), return_inverse=True)
    _, r = np.unique(raters.reshape(-1), return_inverse=True)
    values = 100 * difference.reshape(-1)
    shape = (n.max() + 1, r.max() + 1)
    numer = np.zeros(shape)
    denom = np.zeros(shape)
    np.add.at(numer, (n, r), values)
    np.add.at(denom, (n, r), 1)
    rng = np.random.default_rng(74331)
    left, right = [rng.multinomial(k, np.ones(k) / k, 5000) for k in shape]
    a = ((left @ numer) * right).sum(1)
    b = ((left @ denom) * right).sum(1)
    return [
        float(values.mean()),
        *np.quantile(a[b > 0] / b[b > 0], [0.025, 0.975]).tolist(),
    ]


def sensitivity(mask, keys, held, counts, noun, workers):
    truth = keys[mask, None]
    h = held[mask]
    terms = noun[mask]
    ids = workers[mask]
    present = (h == 0) == (truth == 0)
    out = {
        "workers": len(set(ids.ravel())),
        "individual_role_presence": present.mean(0).tolist(),
    }
    for m in [
        "qwen_ordinary",
        "qwen_presence",
        "gemma_presence",
        "gemma_presence_adjusted",
        "codex_strict",
        "combined",
    ]:
        a = counts[m][mask, None]
        gap = present.astype(float) - ((a == 0) == (truth == 0))
        out[m] = crossed_ci(gap, terms, ids)
    return out


def rank(mask, pairs, key, scores, held, noun):
    zero = []
    positive = []
    for pair in sorted(set(pairs[mask])):
        zero.append(np.flatnonzero((pairs == pair) & (key == 0))[0])
        positive.append(np.flatnonzero((pairs == pair) & (key > 0))[0])
    # One actual held-out human count on each image. A tied presence
    # assignment scores 1/2. Its expected ranking equals balanced accuracy.
    click = (held == 0).mean(axis=1)
    human = 0.5 + 0.5 * (click[zero] - click[positive])
    out = {}
    for name, values in scores.items():
        # Upper bound for a *single global threshold* on these observed scores.
        # This intentionally uses test labels and is descriptive only.
        unique = np.unique(values[mask])
        pred = values[mask, None] >= unique
        ok = np.mean(pred == (key[mask, None] == 0), axis=0)
        correct = 0.5 + 0.5 * np.sign(values[zero] - values[positive])
        out[name] = {
            "best_scalar_in_sample": ok.max(),
            "rank": correct.mean(),
            "human_minus_machine": ci(human - correct, noun[zero]),
        }
    return out


def incremental(mask, baseline, augmented, key, noun, worker):
    truth = key[mask, None] == 0
    base = expit(baseline[mask, None])
    plus = augmented[mask]
    base_right = (base >= 0.5) == truth
    plus_right = (plus >= 0.5) == truth
    return {
        "automatic_brier": float(((base - truth) ** 2).mean()),
        "with_one_brier": float(((plus - truth) ** 2).mean()),
        "automatic_accuracy": float(base_right.mean()),
        "with_one_accuracy": float(plus_right.mean()),
        "gain_pp": crossed_ci(
            plus_right.astype(float) - base_right, noun[mask], worker[mask]
        ),
    }


def run(path):
    common = create()
    items = [dict(r, gen=g) for g in GENERATORS for r in read(g + "_labels.jsonl")]
    counts, scores, pos = predictions(path, items)
    augmented = calibrate(scores, counts, pos, items)
    dataset, pairs, noun = matched_split(items)
    worker = np.array([r["worker"] for r in items])
    group = np.array([r["group"] for r in items])
    key = np.array([r["key"] for r in items])
    held = np.array([r["answers"] for r in items])
    values = {name: measures(key, held, arr) for name, arr in counts.items()}
    values["human"] = measures(key, held)
    data = {}
    for g in GENERATORS:
        pop = json.loads((ROOT / (g + "_pool.json")).read_text())
        sub = (dataset == g) & (pairs != "")
        out = {
            "pool": pop,
            "common": common,
            "ranking": rank(sub, pairs, key, scores, held, noun),
            "incremental": incremental(
                sub, scores["combined"], augmented, key, noun, worker
            ),
        }
        for k, mask in [
            ("paired", sub),
            ("noun_only", sub & (group != "color")),
            *[(name, sub & (group == name)) for name in ("single", "multi", "color")],
        ]:
            out[k] = report(
                mask, values, key, noun, contrasts=k in ("paired", "noun_only")
            )
        if g == "dalle_3":
            nat = np.array([r["natural"] for r in items])
            capacity = sum(s["keyed_0_8"] - s["zero"] for s in pop.values())
            w = np.where(key == 0, 1, capacity / ((key > 0) & nat).sum())
            out["natural"] = report(nat, values, key, noun, w, False)
        out["sensitivity"] = sensitivity(sub, key, held, counts, noun, worker)
        data[g] = out
    return data


if __name__ == "__main__":
    path = HERE / "scores.npz"
    if "--rebuild" in sys.argv:
        path = ROOT / "rebuilt.npz"
        freeze(path)
    res = run(path)
    (ROOT / "results.json").write_text(json.dumps(res, indent=2))
    for k, t in res.items():
        values = t["paired"]["metrics"]
        print(k, {m: round(v["presence"], 3) for m, v in values.items()})
