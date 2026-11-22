"""Compare third-label purchases at fixed initial screens on novel clips."""

import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from contrastive import embed
from learn import SCORES, basis, getdata, knn_error, labels, matrices
from report import bootstrap, gains
from teacher import pools
from torch.nn.functional import normalize

DRAWS = 40
SEED = 79046


def prob(logits):
    x = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def hot(labels):
    return np.eye(3, dtype=np.float32)[labels]


def expected_cost(groups, scores):
    # Enumerate all ordered, distinct respondent allocations, equally likely within each item.
    counts = defaultdict(lambda: defaultdict(float))
    for k, g in enumerate(groups):
        weight = 1 / (len(g) * (len(g) - 1) * (len(g) - 2))
        picks = {name: v[k].argmax() for name, v in scores.items()}
        for s1, s2, probe in permutations(g, 3):
            valid = {s1[3], s2[3]}
            passed = probe[3] in valid
            kinds = ["all"]
            if len(valid) == 1:
                kinds.append("unanimous")
            else:
                kinds.append("split")
                if picks["historical"] not in valid:
                    kinds.append("hard")
            for kind in kinds:
                result = counts[kind]
                result["attempts"] += weight
                result["accept"] += passed * weight
                result["reject"] += (not passed) * weight
                result["split_accept"] += (passed and len(valid) == 2) * weight
                for t in (5, 10):
                    result[f"accept_within_{t}"] += (
                        passed and 0 < probe[5] <= t
                    ) * weight
                for name, pick in picks.items():
                    result[f"auto_pass_{name}"] += (pick in valid) * weight
    return {k: {key: round(v, 4) for key, v in counts[k].items()} for k in counts}


def draw(acquisition, other, rng, scores):
    n = len(acquisition)
    questions = np.array(
        [g[rng.choice(len(g), size=3, replace=False)] for g in acquisition]
    )
    votes = hot(questions[:, :, 3].astype(int))
    screen = votes[:, 0] + votes[:, 1]
    allowed = screen > 0
    split = allowed.sum(axis=1) == 2
    arrived = votes[:, 2]
    accepted = (allowed * arrived).sum(axis=1) > 0
    extra = np.array(
        [
            other[i][rng.integers(len(other[i]))]
            for i in rng.choice(len(other), size=n, replace=False)
        ]
    )
    all_items = np.concatenate([questions[:, 0], extra])
    attempt = {
        "all": np.ones(n, dtype=bool),
        "split": split,
        "hard": split & ~allowed[np.arange(n), scores["historical"].argmax(axis=1)],
        "split5": split,
    }
    base = np.vstack([screen, np.zeros_like(screen)])
    arms = {"screen": base}
    sources = {"status": screen / 2, "human": arrived}
    for name in ["fixed", "historical"]:
        restricted = np.where(allowed, scores[name], -np.inf)
        sources[name] = hot(restricted.argmax(axis=1))
        if name == "historical":
            sources["soft_history"] = prob(restricted)
    extra_labels = hot(labels(extra))
    for policy, try_mask in attempt.items():
        timely = try_mask
        if policy == "split5":
            seconds = questions[:, 2, 5]
            timely = try_mask & (seconds > 0) & (seconds <= 5)
        mask = timely & accepted
        for name, source in sources.items():
            updated = base.copy()
            updated[:n][mask] += source[mask]
            assert np.allclose(updated.sum(axis=1)[:n], 2 + mask)
            arms[f"{policy}/{name}"] = updated
        keep = base.copy()
        keep[:n][timely] += arrived[timely]
        arms[f"{policy}/keep_rejected"] = keep
        if policy != "split5":
            new = base.copy()
            m = try_mask.sum()
            new[n : n + m] = extra_labels[:m]
            arms[f"{policy}/extra"] = new
    return all_items, arms


def fit_batch(x, idx, counts):
    # Independent copies of the existing metric. Counting repeated choices
    # gives the same objective as the original per-observation cross entropy.
    count = torch.as_tensor(counts)
    total = count.sum((1, 2))
    identity = torch.eye(x.shape[-1])
    w = torch.nn.Parameter(identity.repeat(len(count), 1, 1))
    opt = torch.optim.Adam([w], lr=0.01)
    i, j = (torch.as_tensor(index) for index in idx)
    for _ in range(80):
        v = normalize(x @ w, dim=-1)
        similarity = v @ v.transpose(1, 2)
        lp = (similarity[:, i, j] / 0.25).log_softmax(-1)
        loss = -(count * lp).sum((1, 2)) / total + 0.1 * (w - identity).square().sum(
            (1, 2)
        ) / len(identity)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        v = normalize(x @ w, dim=-1)
        return (v @ v.transpose(1, 2)).numpy()


def summarize(stats, weight):
    means = {arm: np.asarray(x).mean(axis=0) for arm, x in stats.items()}
    differences = {}
    variation = {}
    for arm, human in means.items():
        if not arm.endswith("/human"):
            continue
        policy = arm.split("/")[0]
        for reference, comparison in means.items():
            if reference != "screen" and not reference.startswith(policy + "/"):
                continue
            if reference == arm:
                continue
            tag = policy + "/human_minus_" + reference.split("/")[-1]
            differences[tag] = human - comparison
            per_draw = np.asarray(stats[arm]).mean(axis=1) - np.asarray(
                stats[reference]
            ).mean(axis=1)
            variation[tag] = round(float(np.std(per_draw, ddof=1)), 6)
    return {
        "scores": {k: round(float(v.mean()), 6) for k, v in means.items()},
        "differences": {
            k: [round(float(x), 5) for x in v]
            for k, v in gains(differences, weight).items()
        },
        "allocation_sd_of_difference": variation,
    }


def main():
    torch.set_num_threads(2)
    _, trials, raw, tr, te, truth = getdata()
    del raw["human"]
    groups, other = pools(trials["train"])
    targets = np.stack([g[0] for g in groups])
    test = trials["new_test"]
    assert not np.isin(trials["train"][:, :3], test[:, :3]).any()
    assert len(test) == 2196 and len(np.unique(test[:, 4])) == 17
    target = hot(labels(test))
    sim, _, _ = basis(raw, tr)
    x = embed(sim["ensemble"], tr)
    ix = matrices(targets)
    teacher = np.load("transfer/teacher.npz")
    assert np.array_equal(teacher["targets"], targets[:, :3])
    scores = {
        "fixed": sim["ensemble"][ix],
        "historical": teacher["logits"],
        "caption": sim["auto"][ix],
        "pose": sim["pose"][ix],
    }
    counts = expected_cost(groups, scores)
    trial_idx = matrices(test)
    stats = defaultdict(lambda: defaultdict(list))
    rng = np.random.default_rng(SEED)
    for r in range(DRAWS):
        items, arms = draw(groups, other, rng, scores)
        v = fit_batch(x, matrices(items), np.stack(list(arms.values())))
        p = prob(v[:, trial_idx[0], trial_idx[1]] / 0.25)
        assert np.isfinite(p).all()
        outside = knn_error(v[:, te[:, None], tr[None, :]], truth, tr, te)
        for i, arm in enumerate(arms):
            stats["accuracy"][arm].append(
                (p[i].argmax(axis=1) == labels(test)).astype(float)
            )
            stats["brier"][arm].append(((p[i] - target) ** 2).sum(axis=1))
            for dim, att in enumerate(SCORES):
                stats[att + "_mae"][arm].append(outside[i, :, dim])
        if (r + 1) % 10 == 0:
            print(r + 1, flush=True)
    weights = bootstrap(test)
    n = len(te)
    clips = np.random.default_rng(92115).multinomial(n, [1 / n] * n, size=4000) / n
    metrics = {
        k: summarize(v, clips if k.endswith("_mae") else weights)
        for k, v in stats.items()
    }
    result = {
        "draws": DRAWS,
        "seed": SEED,
        "screening_cost": 2 * len(groups),
        "costs": counts,
        "metrics": metrics,
    }
    Path("transfer/results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
