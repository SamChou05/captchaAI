"""Do additional text-quality grades improve best-of-five image selection?"""

import ast
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SCORES = [
    "ocr_confidence",
    "model_score",
    "model_score1",
    "qwen_score",
    "topiq_score",
    "topiq_score1",
    "glm_score",
    "qwen_whiten_score",
    "glm_whiten_score",
]


def load():
    df = pd.read_csv("ratings.csv")
    for col, out in [("result_x", "score_text"), ("result_y", "score_overall")]:
        df[col] = df[col].map(ast.literal_eval)
        assert np.allclose(df[col].map(np.mean), df[out])
    keys = ["generator_name", "prompt_num"]
    pools = df.groupby(keys).filter(lambda g: len(g) == 5).sort_values(keys + ["seed_num"])
    assert len(pools) == 1315
    assert (pools.groupby(keys).seed_num.nunique() == 5).all()
    pools["glm_whiten_score"] = pools.glm_whiten_score.fillna(pools.glm_score)
    n = len(pools) // 5
    q = pools[["score_text", "score_overall"]].to_numpy().reshape(n, 5, 2)
    h = np.array([r + [np.nan] * (10 - len(r)) for r in pools.result_x]).reshape(n, 5, 10)
    assert np.isfinite(h).sum(axis=2).min() >= 2
    x = pools[SCORES].to_numpy().reshape(n, 5, -1)
    gen = pools.generator_name.to_numpy()[::5]
    prompt = pools.prompt_num.to_numpy()[::5]
    return x, q, h, gen, prompt


def relative(x):
    return x - x.mean(axis=1, keepdims=True)


def splits(gen, prompt):
    # Every test group has a generator and a prompt absent from its fit.
    def pieces(vals, n):
        distinct = np.unique(vals)
        for _, ix in KFold(n, shuffle=True, random_state=18).split(distinct):
            yield np.isin(vals, distinct[ix])

    for g in pieces(gen, 3):
        for p in pieces(prompt, 5):
            yield np.flatnonzero(~(g | p)), np.flatnonzero(g & p)


def ridge(x, target, train):
    z = x.reshape(-1, x.shape[-1])
    a = x[train].reshape(-1, x.shape[-1])
    scale = StandardScaler().fit(a)
    fit = Ridge(alpha=20).fit(scale.transform(a), target.flatten())
    return fit.predict(scale.transform(z)).reshape(-1, 5)


def selection(score, q):
    # Equal probability for tied best candidates.
    mask = score == score.max(axis=1, keepdims=True)
    return (mask[:, :, None] * q).sum(axis=1) / mask.sum(axis=1)[:, None]


def single_grade(q, h):
    n = np.isfinite(h).sum(axis=2, keepdims=True)
    return (n * q[:, :, 0, None] - h) / (n - 1)


def correction(prior, absolute, q, h, train):
    # Fit only one scalar. The vote corrects the gap between this image and an alternative.
    residual = h[train] - absolute[train, :, None]
    remainder = single_grade(q[train], h[train])
    err = q[train, :, 0] - prior[train]
    other = (err.sum(axis=1, keepdims=True) - err) / 4
    target = remainder - prior[train, :, None] - other[:, :, None]
    return np.nanmean(residual * target, axis=2).sum() / np.nanmean(residual**2, axis=2).sum()


def one_query(prior, absolute, weight, q, h):
    # Review the provisionally best candidate. Retain or switch to the runner-up.
    order = np.argsort(-prior, axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    ix = np.arange(len(q))
    vote = h[ix, first]
    p = prior[ix, first, None] + weight[:, None] * (vote - absolute[ix, first, None])
    switch = p < prior[ix, second, None]
    remainder = single_grade(q, h)[ix, first]
    text = np.where(switch, q[ix, second, 0, None], remainder)
    overall = np.where(switch, q[ix, second, 1, None], q[ix, first, 1, None])
    valid = np.isfinite(vote)
    full = np.stack((text, overall), axis=2)
    return np.nansum(np.where(valid[:, :, None], full, np.nan), axis=1) / valid.sum(axis=1)[
        :, None
    ], switch.sum(axis=1) / valid.sum(axis=1)


def five_queries(prior, absolute, weight, q, h):
    # Integrate exactly over one independent draw from each of the five ballot lists.
    # Condition on a chosen candidate's voter. Multiply by the probability all other scores lose.
    adjusted = prior[:, :, None] + weight[:, None, None] * (h - absolute[:, :, None])
    valid = np.isfinite(h)
    n = valid.sum(axis=-1)
    probs = valid / n[:, :, None]
    for i in range(5):
        s = adjusted[:, i, :, None]
        for j in range(5):
            if i == j:
                continue
            v = adjusted[:, j, None, :]
            ok = (s > v) if j < i else (s >= v)  # ties resolved by seed order
            probs[:, i] *= ok.sum(axis=2) / n[:, j, None]
    assert np.allclose(probs.sum(axis=(1, 2)), 1)
    leave = single_grade(q, h)
    return np.c_[np.nansum(probs * leave, axis=(1, 2)), (probs * q[:, :, 1, None]).sum(axis=(1, 2))]


def direct(x, q, h, folds):
    # Features for ranking are deviations from the pool's mean. For the rating
    # residual, estimate the absolute expected grade including the pool's quality.
    rel = relative(x)
    both = np.concatenate([x, rel], axis=2)
    estimates = np.empty_like(q[:, :, 0])
    levels = np.empty_like(estimates)
    weights = np.empty(len(q))
    for train, test in folds:
        prior = ridge(rel, relative(q[train, :, 0]), train)
        absolute = ridge(both, q[train, :, 0], train)
        weights[test] = correction(prior, absolute, q, h, train)
        estimates[test] = prior[test]
        levels[test] = absolute[test]
    auto = selection(estimates, q)
    one, switch = one_query(estimates, levels, weights, q, h)
    five = five_queries(estimates, levels, weights, q, h)
    zero = np.zeros_like(estimates)
    person_only = five_queries(zero, zero, np.ones_like(weights), q, h)
    return (
        {"automatic": auto, "one": one, "five": five, "human_only_five": person_only},
        switch,
        weights,
    )


def random_votes(voters, rng):
    valid = np.isfinite(voters).sum(axis=2)
    ix = rng.integers(valid)
    return np.take_along_axis(voters, ix[:, :, None], axis=2).squeeze(axis=2)


def learn(x, q, h, folds, budget, history):
    estimates = {
        k: np.zeros((len(q), 2)) for k in ["prior", "human", "pseudo", "ocr", "full_panel"]
    }
    rel = relative(x)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        for train, test in folds:
            draw = rng.permutation(train)
            old = draw[:history]
            new = draw[history : history + budget // 5]
            assert len(new) * 5 == budget
            if history:
                base = ridge(rel, relative(q[old, :, 0]), old)
            else:
                # model_score1 is the strongest released individual specialist score.
                base = rel[:, :, SCORES.index("model_score1")]
            estimates["prior"][test] += selection(base[test], q[test]) / 20
            new_votes = random_votes(h[new], rng)
            ocr = rel[new, :, 0]
            ocr = ocr / ocr.std() * base[new].std()
            targets = {
                "human": relative(new_votes),
                "pseudo": base[new],
                "ocr": ocr,
                "full_panel": relative(q[new, :, 0]),
            }
            for name, values in targets.items():
                if history:
                    # Equal weight per historical and new image.
                    target = np.concatenate([relative(q[old, :, 0]), values])
                else:
                    target = values
                pred = ridge(rel, target, np.r_[old, new])
                estimates[name][test] += selection(pred[test], q[test]) / 20
    return estimates


def interval(a, b, clusters):
    ids, idx = np.unique(clusters, return_inverse=True)
    sums = np.zeros((len(ids), 2))
    diff = a - b
    np.add.at(sums, idx, diff)
    n = np.bincount(idx)
    picked = np.random.default_rng(51).integers(len(n), size=(5000, len(n)))
    draws = sums[picked].sum(axis=1) / n[picked].sum(axis=1)[:, None]
    return {
        k: [float(diff[:, j].mean()), *np.quantile(draws[:, j], [0.025, 0.975])]
        for j, k in enumerate(["text", "overall"])
    }


def report(a):
    return {"text": float(a[:, 0].mean()), "overall": float(a[:, 1].mean())}


def main():
    x, q, h, gen, prompt = load()
    folds = list(splits(gen, prompt))
    output = {
        "sample": {
            "groups": len(q),
            "votes": int(np.isfinite(h).sum()),
            "generators": len(set(gen)),
            "prompts": len(set(prompt)),
        }
    }
    raw = {name: selection(x[:, :, i], q) for i, name in enumerate(SCORES)}
    # Equal blend of OCR and the specialist, using differences in ranks.
    raw["blend"] = selection(rankdata(x[:, :, 0], axis=1) + rankdata(x[:, :, 2], axis=1), q)
    raw["random"] = q.mean(axis=1)
    raw["max_recorded_mean"] = selection(q[:, :, 0], q)
    output["raw"] = {k: report(v) for k, v in raw.items()}
    methods, switch, weights = direct(x, q, h, folds)
    output["direct"] = {k: report(v) for k, v in methods.items()}
    output["direct"]["switch_rate"] = float(switch.mean())
    output["direct"]["mean_weight"] = float(weights.mean())
    for clusters, key in [(prompt, "prompt"), (gen, "generator")]:
        output["direct"][key] = {
            name: interval(values, methods["automatic"], clusters)
            for name, values in methods.items()
            if name != "automatic"
        }
    output["direct"]["vs_specialist"] = {
        k: interval(v, raw["model_score1"], prompt) for k, v in methods.items()
    }
    output["learn"] = {}
    for history, budgets in [(0, [50, 200, 500]), (50, [50, 200, 400])]:
        for k in budgets:
            estim = learn(x, q, h, folds, k, history)
            output["learn"][f"{history}_{k}"] = {
                "choices": {name: report(v) for name, v in estim.items()},
                "human_vs": {
                    name: interval(estim["human"], v, prompt)
                    for name, v in estim.items()
                    if name != "human"
                },
            }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
