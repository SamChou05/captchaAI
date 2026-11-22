"""Test whether a count on one rendering predicts judgments on other renderings."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import UNSURE, count, read


def codes(values):
    _, ids = np.unique(values, return_inverse=True)
    return ids


def dataset(folder, models):
    labels = [r for r in read(folder / "labels.jsonl") if r["split"] == "test"]
    get = lambda k: np.array([r[k] for r in labels])
    keys = get("id")
    desired = get("target")
    colored = get("prompt_type") != "numeric_simple"
    answers = np.array([[count(raw) for raw in row] for row in get("raw_answers")])
    features = [desired, colored]
    for path in models:
        values = {r["id"]: r for r in read(path)}
        assert set(keys).issubset(values), path
        v = np.array([count(values[k]["count"]) for k in keys])
        features.extend([v, v == 0, v == desired, np.minimum(3, np.abs(v - desired))])
        if path.stem == "qwen":
            p = np.array([values[k]["probs"] for k in keys])
            features.extend([p[:, 0], p.max(axis=1), p[np.arange(len(p)), desired]])
    return {
        "features": np.column_stack(features).astype(float),
        "noun": get("noun"),
        "prompt": codes(get("prompt")),
        "question": codes(get("question")),
        "worker": codes(get("annot_ids").ravel()).reshape(answers.shape),
        "answers": answers,
        "intended": desired,
    }


def fold(ids, n):
    index = codes(np.asarray(ids).ravel()).reshape(np.shape(ids))
    f = np.arange(index.max() + 1) % n
    np.random.default_rng(712457).shuffle(f)
    return f[index]


def roles(info, siblings):
    prompt = info["prompt"]
    question = info["question"]
    worker = info["worker"]
    rng = np.random.default_rng(21862)
    out = []
    for dst, p in enumerate(prompt):
        if siblings:
            sources = np.where((prompt == p) & (np.arange(len(prompt)) != dst))[0]
        else:
            choices = np.where((question == question[dst]) & (prompt != p))[0]
            sources = rng.choice(choices, min(len(choices), 4), replace=False)
        for src in sources:
            assert info["noun"][src] == info["noun"][dst] and src != dst
            a, b = np.where(worker[dst, :, None] != worker[src, None, :])
            out.extend(zip(np.full_like(a, dst), a, np.full_like(b, src), b))
    return np.array(out).T


def inputs(info, siblings):
    feat = info["features"]
    desired = info["intended"]
    prompt = info["prompt"]
    workers = fold(info["worker"], 3)
    dst, a, src, b = roles(info, siblings)
    prompt_feat = np.stack([feat[prompt == v].mean(axis=0) for v in np.unique(prompt)])
    answers = info["answers"]
    outcome = np.stack([answers == desired[:, None], answers == 0], -1).astype(float)
    x = np.column_stack([feat[dst], feat[src], prompt_feat[prompt[dst]]])
    tap = np.column_stack([outcome[src, b], answers[src, b] == UNSURE])
    y = outcome[dst, a]
    f = fold(info["noun"], 5)[dst]
    return x, tap, y, dst, f, workers[dst, a], workers[src, b]


def ridge(x, y, train, test, dst):
    w = 1 / np.bincount(dst[train])[dst[train]]
    w /= w.sum()
    xt = x[train]
    mt = w @ xt
    scale = np.sqrt(w @ ((xt - mt) ** 2)).clip(1e-6)
    design = (xt - mt) / scale
    intercept = w @ y[train]
    c = design.T * w
    beta = np.linalg.solve(
        c @ design + 0.05 * np.eye(design.shape[1]), c @ (y[train] - intercept)
    )
    return np.clip(intercept + (x[test] - mt) / scale @ beta, 0, 1)


def compare(info, siblings):
    x, tap, y, dst, f, first, second = inputs(info, siblings)
    plus = np.column_stack([x, tap])
    prev = np.full_like(y, np.nan)
    post = np.full_like(y, np.nan)
    for g in range(5):
        for person in range(3):
            train = (first != person) & (second != person) & (f != g)
            test = (first == person) & (second == person) & (f == g)
            for features, result in [(x, prev), (plus, post)]:
                result[test] = ridge(features, y, train, test, dst)
    ok = first == second
    assert np.isfinite(prev[ok]).all() and np.isfinite(post[ok]).all()
    return dst[ok], y[ok], prev[ok], post[ok]


def results(d, siblings):
    items, outcome, prev, post = compare(d, siblings)
    noun = codes(d["noun"])
    samples = np.bincount(items, minlength=len(noun))
    assert samples.min() > 0
    draws = np.random.default_rng(261).integers(
        noun.max() + 1, size=(5000, noun.max() + 1)
    )

    def calc(arr):
        v = np.bincount(items, weights=arr) / samples
        w = np.bincount(noun, weights=v)
        n = np.bincount(noun)
        vals = w[draws].sum(1) / n[draws].sum(1)
        return [float(v.mean()), *np.percentile(vals, [2.5, 97.5])]

    out = {}
    for j, key in enumerate(["requested", "absent"]):
        y = outcome[:, j]
        a = prev[:, j]
        b = post[:, j]
        l = (a - y) ** 2
        r = (b - y) ** 2
        before = ((a > 0.5) == y).astype(float)
        after = ((b > 0.5) == y).astype(float)
        out[key] = {
            "prior": calc(l)[0],
            "post": calc(r)[0],
            "loss_reduction": calc(l - r),
            "old_accuracy": calc(before)[0],
            "new_accuracy": calc(after)[0],
            "decision_gain": calc(after - before),
        }
    return out


def report(d):
    tables = {"all": d}
    keep = d["noun"] != "corkscrew"
    smaller = {key: v[keep] for key, v in d.items()}
    smaller["prompt"] = codes(smaller["prompt"])
    tables["excluding_corkscrew"] = smaller
    return {
        s: {"same_prompt": results(v, True), "other_prompt": results(v, False)}
        for s, v in tables.items()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("models", type=Path, nargs="*")
    ap.add_argument("--save", type=Path)
    opt = ap.parse_args()
    if opt.input.is_dir():
        data = dataset(opt.input, opt.models)
        if opt.save:
            np.savez_compressed(opt.save, **data)
    else:
        with np.load(opt.input) as file:
            data = dict(file)
    print(json.dumps(report(data), indent=2))
