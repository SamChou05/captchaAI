"""Count model transfer from Imagen-D to Muse-B and best-of-five selection."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

CLASSES = np.arange(10)
EYE = np.eye(10)
DRAWS = 64


def distribution(v):
    # A half-integer answer contributes half to each neighboring class during fitting.
    return (EYE[np.floor(v).astype(int)] + EYE[np.ceil(v).astype(int)]) / 2


def detector_distribution(scores):
    cutoffs = np.arange(0.15, 0.51, 0.05)
    detected = (scores[:, :, None] > cutoffs).sum(axis=1)
    return EYE[detected.clip(max=9)].mean(axis=1)


def workers(data, train, test, separate):
    ids = data["annot_ids"]
    eligible = np.ones_like(ids, dtype=bool)
    if separate:
        rng = np.random.default_rng(73814)
        for _ in range(5000):
            fit_ids = rng.choice(np.unique(ids), 7, replace=False)
            inside = np.isin(ids, fit_ids)
            if inside[train].any(1).sum() >= 512 and (~inside[test]).any(1).all():
                eligible[train] = inside[train]
                eligible[test] = ~inside[test]
                return eligible
        raise ValueError("Could not find a worker split covering the test images.")
    return eligible


def features(data, experts):
    q = data["qwen"]
    box = data["grounding"]
    counts = (box > 0.35).sum(1).clip(max=9)
    hist = detector_distribution(box)
    strict = detector_distribution(data["grounding_strict"])
    inputs = [
        np.log(q + 1e-5) / 3,
        q,
        np.pad(q[:, :-1], ((0, 0), (1, 0))),
        np.pad(q[:, 1:], ((0, 0), (0, 1))),
        hist,
        strict,
        EYE[counts],
        np.minimum(3, np.abs(counts[:, None] - CLASSES)) / 3,
    ]
    prior = [q]
    for name in experts:
        p = data[name + "_distribution"]
        inputs += [p, np.abs(p.argmax(1)[:, None] - CLASSES).clip(max=3) / 3]
        if name != "molmo_points":
            prior.append(p)
    bias = np.broadcast_to(EYE, (len(q), 10, 10))
    return np.concatenate([np.stack(inputs, axis=-1), bias], axis=-1), np.mean(
        prior, axis=0
    )


def adjust(x, prior, train, test, targets):
    """Fit shared evidence weights and ten count intercepts around a frozen model."""
    offset = np.log(0.99 * prior + 0.001)
    v = x[train].reshape(-1, x.shape[-1])
    labels = targets[train]

    def objective(w):
        logits = offset[train] + (v @ w).reshape(-1, 10)
        error = softmax(logits, axis=1) - labels
        loss = logsumexp(logits, axis=1).sum() - (labels * logits).sum() + 0.5 * w @ w
        return loss, v.T @ error.ravel() + w

    opt = minimize(objective, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True)
    assert opt.success, opt.message
    return softmax(offset[test] + x[test] @ opt.x, axis=1)


def bootstrap(nouns):
    _, group = np.unique(nouns, return_inverse=True)
    n = group.max() + 1
    rng = np.random.default_rng(491108)
    w = rng.multinomial(n, np.ones(n) / n, 5000)[:, group]
    return w / w.sum(1, keepdims=True)


def for_target(prob, target):
    return prob[np.arange(len(target)), target].reshape(-1, 5)


def direct_review(votes, target, pred, weights):
    correct = (votes == target[:, None]).reshape(-1, 5, 5)
    score = for_target(pred, target)
    rng = np.random.default_rng(21711)
    n = len(correct)
    idx = np.arange(n)
    averages = defaultdict(lambda: np.zeros(n))
    for _ in range(2000):
        draw = rng.integers(0, 5, (n, 5, 1))
        supporting = np.take_along_axis(correct, draw, -1).squeeze(-1)
        heldout = (correct.sum(-1) - supporting) / 4
        order = np.lexsort((rng.random(score.shape), -score), axis=1)
        first = order[:, 0]
        choices = {0: first, 1: np.where(supporting[idx, first], first, order[:, 1])}
        for budget in (3, 5):
            pool = order[:, :budget]
            agrees = np.take_along_axis(supporting, pool, axis=1)
            choices[budget] = pool[idx, agrees.argmax(1)]
        for budget, choice in choices.items():
            averages[budget] += heldout[idx, choice] / 2000
    results = {}
    for budget, avg in averages.items():
        delta = avg - averages[0]
        results[budget] = {
            "value": avg.mean(),
            "delta": delta.mean(),
            "ci95": np.percentile(weights @ delta, [2.5, 97.5]).tolist(),
        }
    return results


def automatic(data):
    q = data["qwen"]
    for k in ("codex", "molmo", "molmo_points"):
        # An unparsed response in an ensemble falls back to the available Qwen distribution.
        count = data[k].clip(max=9)
        data[k + "_distribution"] = np.where((count < 0)[:, None], q, EYE[count])
    c = data["codex_distribution"]
    m = data["molmo_distribution"]
    mp = data["molmo_points_distribution"]
    g = detector_distribution(data["grounding"])
    local = (q + m + mp + g) / 4
    all_models = (4 * local + c) / 5
    models = {
        "Grounding DINO": EYE[(data["grounding"] > 0.35).sum(1).clip(max=9)],
        "Qwen": q,
        "Qwen presence": data["qwen_presence"],
        "Codex": c,
        "Molmo direct": m,
        "Molmo points": mp,
        "Qwen + Codex": (q + c) / 2,
        "Qwen + Codex + Grounding": (q + c + g) / 3,
        "Qwen + Molmo": (q + m) / 2,
        "Qwen + Molmo + Codex": (q + m + c) / 3,
        "All models": all_models,
        "Local models": local,
        "All with presence": (all_models * 5 + data["qwen_presence"]) / 6,
    }
    return models, local, all_models


def run(data, separate_workers=False):
    train = np.flatnonzero(data["split"] == "train")
    test = np.flatnonzero(data["split"] == "test")
    assert (len(train), len(test)) == (635, 640)
    assert set(data["noun"][train]).isdisjoint(data["noun"][test])
    assert set(data["dataset_id"][train]).isdisjoint(data["dataset_id"][test])
    prompt_ids = data["dataset_id"][test].reshape(-1, 5)
    assert (prompt_ids == prompt_ids[:, :1]).all()
    weights = bootstrap(data["noun"][test[::5]])
    votes = data["answers"].clip(max=9)
    allowed = workers(data, train, test, separate_workers)
    panel = ((votes[test, :, None] == CLASSES) * allowed[test, :, None]).sum(axis=1)
    panel = panel / allowed[test].sum(axis=1, keepdims=True)
    modal = panel.argmax(1)
    include = (panel.max(1) >= 0.8) & (allowed[test].sum(1) >= 3)
    buckets = [
        include & (modal >= lo) & (modal <= hi)
        for lo, hi in [(0, 0), (1, 4), (5, 8), (9, 9)]
    ]
    target = data["target"][test]
    correct = for_target(panel, target)
    train = train[allowed[train].any(axis=1)]
    matched = train[data["matched"][train]]
    assert (data["codex"] >= 0).all()
    models, local, all_models = automatic(data)
    c = models["Codex"]
    scores = defaultdict(list)
    by_count = defaultdict(list)

    def record(name, prob):
        hat = prob.argmax(1)
        person = panel[np.arange(len(hat)), hat]
        matches = (hat == modal) & include
        p = for_target(prob, target)
        top = p == p.max(axis=1, keepdims=True)
        kept = (top * correct).sum(1) / top.sum(1)
        brier = (p * p - 2 * p * correct + correct).mean(axis=1)
        result = np.stack(
            [
                person.reshape(-1, 5).mean(1),
                matches.reshape(-1, 5).mean(1),
                include.reshape(-1, 5).mean(1),
                kept,
                brier,
            ],
            axis=-1,
        )
        scores[name].append(result)
        by_count[name].append([matches[b].mean() for b in buckets])

    for name, p in models.items():
        record(name, p[test])
    designs = {
        "Local experts": features(data, ["molmo", "molmo_points"]),
        "All experts": features(data, ["molmo", "molmo_points", "codex"]),
    }
    hard = train[np.argsort(all_models[train].max(axis=1))[: len(train) // 4]]
    rng = np.random.default_rng(341023)
    for _ in range(DRAWS):
        picked = (rng.random(allowed.shape) * allowed).argmax(1)
        human = distribution(votes[np.arange(len(votes)), picked])
        pool = rng.permutation(train)
        tasks = [(pool[:b], b) for b in (64, 256, 512)]
        tasks.append((pool[np.isin(pool, hard)][:64], "64 uncertain"))
        if len(matched) == 128:
            tasks.append((matched, 128))
        for subset, budget in tasks:
            labels = {
                "Human": human,
                "Automatic": all_models,
                "Codex": c,
                "Local": local,
            }
            if budget == 512:
                labels["Intended"] = EYE[data["target"]]
                if not separate_workers:
                    labels["Five votes"] = distribution(votes).mean(axis=1)
            for method, (x, prior) in designs.items():
                for origin, y in labels.items():
                    name = f"{method} / {budget} / {origin}"
                    record(name, adjust(x, prior, subset, test, y))

    def combine(v):
        return np.stack(
            [v[..., 0], v[..., 1] / v[..., 2], v[..., 3], v[..., 4]], axis=-1
        )

    per_prompt = {k: np.mean(v, axis=0) for k, v in scores.items()}
    boot = {k: combine(weights @ v) for k, v in per_prompt.items()}
    intervals = {}
    for k, v in boot.items():
        if k.endswith(" / Human"):
            others = [
                "Qwen + Codex + Grounding",
                "Qwen + Molmo + Codex",
                "All models",
                k.replace(" / Human", " / Automatic"),
                k.replace(" / Human", " / Codex"),
            ]
            if k.startswith("Local"):
                others.extend(["Local models", k.replace(" / Human", " / Local")])
            for other in others:
                intervals[k + " vs " + other] = np.percentile(
                    v - boot[other], [2.5, 97.5], axis=0
                ).T.tolist()

    result = {
        "train": len(train),
        "test": len(test),
        "high_consensus": int(include.sum()),
        "random_selection": correct.mean(),
        "oracle_selection": correct.max(1).mean(),
        "prompts_with_no_correct_votes": int(np.sum(correct.max(1) == 0)),
        "score_fields": [
            "individual_agreement",
            "high_consensus_accuracy",
            "selected_target_share",
            "target_brier",
        ],
        "scores": {k: combine(v.mean(axis=0)).tolist() for k, v in per_prompt.items()},
        "delta95": intervals,
        "visible_count_bins": ["0", "1–4", "5–8", "9+"],
        "high_consensus_by_bin": [int(b.sum()) for b in buckets],
        "accuracy_by_bin": {
            k: np.mean(v, axis=0).tolist() for k, v in by_count.items()
        },
    }
    if not separate_workers:
        result["direct_review"] = {
            k: direct_review(votes[test], target, models[k][test], weights)
            for k in ("Qwen + Codex", "Qwen + Molmo + Codex", "All models")
        }
    return result


if __name__ == "__main__":
    with np.load(Path(__file__).with_name("cases.npz")) as bundle:
        data = dict(bundle)
    print(
        json.dumps({"full": run(data), "separate_workers": run(data, True)}, indent=2)
    )
