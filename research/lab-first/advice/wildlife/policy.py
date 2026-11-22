"""Learn how an AI message changes human decisions from 128 people's individual answers."""

import numpy as np
from study import pools, sample

REAL = ["person", "person_zero", "accepted", "all_people"]
DRAWS = 100


def fixed(d):
    posterior = d.design(d.posterior)
    good = d.hint[d.i]
    ones = np.ones(len(d.i))
    pred = dict(
        always_show=ones,
        always_hide=-ones,
        positive_only=2 * good - 1,
        negative_only=1 - 2 * good,
    )
    for name, p in [
        ("posterior", d.posterior),
        ("generalist", d.generalist),
        ("reader", d.reader),
        ("qwen", d.qwen),
        ("detector", d.md),
    ]:
        agree = np.where(good, p[d.i], 1 - p[d.i])
        pred[name + "_agree"] = agree - 0.5
    pred["key_rule"] = np.where(d.hint[d.i] == d.gold[d.i], 1.0, -1.0)
    estimates = dict(
        mechanism=posterior["mechanism"],
        effect_reader=posterior["delta"]["reader"],
        effect_qwen=posterior["delta"]["qwen"],
        effect_blend=posterior["delta"]["blend"],
    )
    out = {
        k: np.broadcast_to(v, (3, 1, len(v))) for k, v in {**pred, **estimates}.items()
    }
    return out, set(estimates)


def fit(d, n=128, draws=DRAWS):
    rng = np.random.default_rng(90475)
    noise = np.random.default_rng(2460)
    all, numeric = fixed(d)
    seen = d.design(d.gold)
    unknown = d.design(d.posterior)
    targets = {r: d.target(d.correct, d.partition != r) for r in range(3)}
    x = seen["x"]
    prior = seen["delta"]["blend"]
    px = unknown["x"]
    future = unknown["delta"]["blend"]
    k = x.shape[1]
    penalty = np.eye(k) * 64
    penalty[0, 0] = 16
    info = []
    for rot in range(3):
        more = targets[rot]
        for fold in range(5):
            dst = d.fold == fold
            mu = x[~dst].mean(0)
            mu[0] = 0
            sd = x[~dst].std(0).clip(1e-6)
            sd[0] = 1
            raw = (x - mu) / sd
            test = (px[dst] - mu) / sd
            _, freq = pools(d, fold)
            common = raw.T * (freq * n / 2)
            expected_gram = common @ raw + penalty
            upper = more[:, 1] - more[:, 0]
            full = np.linalg.solve(expected_gram, common @ (upper - prior))
            for trial in range(draws):
                idx, hidden, shown, pi = sample(d, rot, fold, n, rng)
                info.append([len(set(d.i[idx])), int(hidden.sum() + shown.sum())])
                response = shown - hidden
                mean = seen["expected"]["blend"][idx]
                synthetic = noise.binomial(1, mean[:, 1]) - noise.binomial(
                    1, mean[:, 0]
                )
                p = prior[idx]
                y = dict(
                    person=response - p,
                    person_zero=response,
                    synth_random=synthetic - p,
                    synth_expected=p,
                    reader_expected=seen["delta"]["reader"][idx],
                    qwen_expected=seen["delta"]["qwen"][idx],
                    shuffle=noise.permutation(response) - p,
                )
                features = raw[idx]
                gram = features.T @ features + penalty
                coeff = np.linalg.solve(
                    gram, features.T @ np.stack(list(y.values()), 1)
                )
                estimates = dict(zip(y, coeff.T))
                # Retain only correct response contexts+arms, total budget and known design.
                successes = features[shown > 0].sum(0) - features[hidden > 0].sum(0)
                assert np.allclose(successes, features.T @ response)
                estimates["accepted"] = np.linalg.solve(
                    expected_gram, successes - common @ prior
                )
                estimates["all_people"] = full
                for name, beta in estimates.items():
                    if name not in all:
                        all[name] = np.zeros((3, draws, len(d.i)))
                    carry = name not in [
                        "person_zero",
                        "synth_expected",
                        "reader_expected",
                        "qwen_expected",
                    ]
                    delta = test @ beta + (future[dst] if carry else 0.0)
                    all[name][rot, trial, dst] = delta
                    numeric.add(name)
    return all, numeric, np.mean(info, 0)


def weights(d, boot, joint=True):
    rng = np.random.default_rng(221452)
    _, ids = np.unique(d.station[d.i], return_inverse=True)
    n = ids.max() + 1
    counts = rng.multinomial(n, np.full(n, 1 / n), size=boot)
    w = np.vstack([np.ones(n), counts])[:, ids] * d.weight
    people = np.ones((boot + 1, len(d.partition)))
    if joint:
        people[1:] = rng.exponential(size=people[1:].shape)
    return w, people


def values(d, policies, numeric, boot, joint):
    g, people = weights(d, boot, joint)
    out = {k: {} for k in policies}
    match = d.hint[d.i] == d.gold[d.i]
    for r in range(3):
        y = d.target(d.correct, d.partition == r, people)
        unsure = d.target(d.unsure, d.partition == r, people)

        def avg(value, w=g):
            return (value * w).sum(-1) / w.sum(-1)

        diff = y[:, :, 1] - y[:, :, 0]

        def store(row, v, k):
            out[row][k] = out[row].get(k, 0) + v / 3

        for name, weights_ in policies.items():
            v = weights_[r]
            show = (v > 0).mean(0)
            outcome = y[:, :, 0] + diff * show
            store(name, avg(outcome), "accuracy")
            store(
                name,
                avg(unsure[:, :, 0] + (unsure[:, :, 1] - unsure[:, :, 0]) * show),
                "unsure",
            )
            store(name, avg(show), "shown")
            store(name, avg(outcome, g * match), "right_hint")
            store(name, avg(outcome, g * ~match), "wrong_hint")
            if name in numeric:
                err = (v * v).mean(0) - 2 * v.mean(0) * diff + diff**2
                store(name, avg(err), "effect_mse")
    return out


def interval(delta, scale):
    v = np.r_[delta[0], np.quantile(delta[1:], [0.025, 0.975])]
    return (v * scale).round(6).tolist()


def summarize(d, policies, numeric, boot=2000):
    results = {}
    for kind in ["station", "joint"]:
        data = values(d, policies, numeric, boot, kind == "joint")
        pairs = [("person", k) for k in policies if k != "person"]
        pairs.extend(
            (k, b)
            for k in ["person_zero", "all_people", "accepted"]
            for b in [
                "posterior_agree",
                "effect_blend",
                "always_hide",
                "synth_expected",
            ]
        )
        pairs.extend(
            (k, "always_hide")
            for k in [
                "always_show",
                "key_rule",
                "posterior_agree",
                "effect_blend",
                "mechanism",
            ]
        )
        effects = {}
        for name, comp in pairs:
            if name not in data or comp not in data:
                continue
            k = name + "−" + comp
            effects[k] = {
                m: interval(v - data[comp][m], 1 if m == "effect_mse" else 100)
                for m, v in data[name].items()
                if m in data[comp]
                and m in ["accuracy", "effect_mse", "wrong_hint", "right_hint"]
            }
        results[kind] = effects
    results["scores"] = {
        k: {t: float(v[0]) for t, v in row.items()} for k, row in data.items()
    }
    return results


def describe(d):
    answer = d.condition[:, d.form]
    full = {
        str(k): dict(
            accuracy=d.correct[answer == k].mean(), unsure=d.unsure[answer == k].mean()
        )
        for k in range(4)
    }
    mask = np.zeros(80, bool)
    mask[np.unique(d.i)] = 1
    visual = {}
    for name, p in [
        ("detector", d.md),
        ("posterior", d.posterior),
        ("generalist", d.generalist),
        ("reader", d.reader),
        ("qwen", d.qwen),
    ]:
        v = (p > 0.5) == d.gold
        visual[name] = dict(all80=v.mean(), matched60=v[mask].mean())
    q = np.zeros(4)
    for w in [0, 1]:
        for h in [0, 1]:
            pred = d.direct[:, w, h].argmax(-1)
            correct = pred == (2 * d.gold)
            exposed = (answer == (2 * w + h)).sum(1)
            q[2 * w + h] = np.average(correct, weights=exposed)
    return dict(
        conditions=full,
        visual=visual,
        qwen_under_matched_exposures=q.tolist(),
        contexts=len(d.i),
        stations=len(set(d.station[d.i])),
        images=len(set(d.i)),
        raw_trials=int(d.answer.size),
        matched_trials=int(d.valid[:, :, d.form].sum()),
        fold_workers=np.bincount(d.partition).tolist(),
        cue_correct=(d.hint[mask] == d.gold[mask]).mean(),
    )
