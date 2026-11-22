"""Native aspect-specific preferences for edits of degraded images in TPIPS."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

root = Path(__file__).resolve().parent


def read(file):
    return json.loads((root / file).read_text())


def reader(i):
    key = read(f"key{i}.json")
    answers = read(f"blind{i}/answers.json")
    assert len(key) == len(answers) == 29
    result = {}
    for row in key:
        votes = answers[row["item"]]
        assert len(votes) == len(row["factors"])
        for factor, vote in zip(row["factors"], votes):
            assert 0 <= vote <= 100
            result[row["id"], factor] = (
                vote / 100 if row["left"] == 1 else 1 - vote / 100
            )
    return result


def condition(proportion):
    feasible = [
        (k, n)
        for n in (3, 4, 5)
        for k in range(n + 1)
        if abs(k / n - proportion) < 0.000051
    ]
    assert len(feasible) == 1 or proportion in (0, 1)
    k, n = feasible[0]
    # First voter chooses candidate 2 or candidate 1, respectively.
    weights = np.array([1 - k / n, k / n])
    target = np.clip((k - np.arange(2)) / (n - 1), 0, 1)
    # Check against literal ordered pairs of distinct retained votes.
    actual = np.array([int(i < k) for i in range(n)])
    joint = np.array(
        [
            sum(
                a == first and b == 1
                for i, a in enumerate(actual)
                for j, b in enumerate(actual)
                if i != j
            )
            for first in (0, 1)
        ]
    ) / (n * (n - 1))
    assert np.allclose(target * weights, joint)
    return weights, target


a, b = reader(0), reader(1)
metrics = read("metrics.json")
labels = read("labels.json")
scene, features, weights, target, test, changed = [], [], [], [], [], []
for row in labels:
    sid = row["sample_id"]
    x, y = np.array(metrics[sid])
    for factor in row["factors"]:
        name = factor["name"]
        scene.append(sid)
        test.append(row["edit_type"] == "enhancement")
        changed.append(name == row["target_attribute"])
        features.append([a[sid, name], b[sid, name], *(x - y)])
        w, t = condition(factor["probs"][0])
        weights.append(w)
        target.append(t)
scene = np.array(scene)
test = np.array(test)
changed = np.array(changed)
weights = np.array(weights)
target = np.array(target)
features = np.array(features)
train = ~test
assert set(scene[train]).isdisjoint(scene[test])
assert test.sum() == 68 and len(np.unique(scene[test])) == 13
model = features[:, :2].mean(axis=1)
panel = logit(np.clip(model[:, None], 0.01, 0.99))
specialist = features[:, 2:]
combined = np.column_stack([panel, specialist])
human = np.tile([0.0, 1.0], (len(scene), 1))
size = np.array([(scene == s).sum() for s in scene])
caseweight = 1 / size
caseweight /= caseweight[train].mean()


def fit(x, tap):
    # Symmetric features change sign with swapping candidates. Train only
    # on non-restoration examples. Respondent count does not multiply weight.
    scale = np.sqrt(np.average(x[train] ** 2, axis=0, weights=caseweight[train]))
    x = np.repeat((x / scale)[:, None, :], 2, axis=1)
    if tap:
        x = np.concatenate([x, (human * 2 - 1)[:, :, None]], axis=2)
    xt = x[train].reshape(-1, x.shape[-1])
    wt = (weights * caseweight[:, None])[train].ravel()
    yt = target[train].ravel()

    def loss(beta):
        z = xt @ beta
        return (
            wt @ (np.logaddexp(0, z) - yt * z) + np.sum(beta**2),
            xt.T @ (wt * (expit(z) - yt)) + 2 * beta,
        )

    res = minimize(loss, np.zeros(x.shape[-1]), jac=True, method="BFGS")
    assert np.linalg.norm(res.jac) < 1e-4
    return expit(x @ res.x)


pred = {"copy_human": human, "raw_model": model[:, None]}
for name, x in [("reader", panel), ("specialists", specialist), ("combined", combined)]:
    pred[name] = fit(x, False)
    pred[name + "_tap"] = fit(x, True)


def score(p):
    direction = np.sign(p - 0.5)
    acc = 0.5 + direction * (target - 0.5)
    error = (1 - target) * p**2 + target * (1 - p) ** 2
    return np.column_stack([(acc * weights).sum(1), (error * weights).sum(1)])


values = {key: score(p) for key, p in pred.items()}
under = np.flatnonzero(test)
rank = np.abs(pred["combined"][test, 0] - 0.5)
low = under[np.argsort(rank, kind="stable")[:17]]

report = {}
for scope, idx in [
    ("all", under),
    ("preserved", np.flatnonzero(test & ~changed)),
    ("targeted", np.flatnonzero(test & changed)),
    ("uncertain_quarter", low),
]:
    ids = np.unique(scene[idx])
    groups = [idx[scene[idx] == s] for s in ids]
    rng = np.random.default_rng(12604)
    draw = rng.integers(len(ids), size=(5000, len(ids)))

    def summary(v, groups=groups, draw=draw):
        means = np.array([v[g].mean(0) for g in groups])
        ends = np.quantile(means[draw].mean(axis=1), [0.025, 0.975], axis=0)
        return dict(
            zip(["agreement", "brier"], np.vstack([means.mean(0), ends]).T.tolist())
        )

    out = {"sources": len(ids), "factors": len(idx)}
    out["methods"] = {k: summary(v) for k, v in values.items()}
    out["increment"] = {
        k: summary(values[k + "_tap"] - values[k])
        for k in ["reader", "combined", "specialists"]
    }
    report[scope] = out
print(json.dumps(report, indent=2))
