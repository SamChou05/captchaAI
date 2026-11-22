"""Board-specific opening coverage and validation. All puzzles are from the offline research release."""

import json
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy.special import comb

from analysis import boot, interval, parse_model


def top(p, k):
    if k >= p.shape[-1]:
        return np.ones_like(p)
    score = np.partition(p, -k, axis=-1)[..., [-k]]
    ties = p == score
    high = p > score
    portion = (k - high.sum(-1, keepdims=True)) / ties.sum(-1, keepdims=True)
    return high + portion * ties


def strategies(p, t, j, n):
    z = {k: x[:, :n].mean(0) for k, x in zip(p["names"], p["open_probs"][t, j])}
    z["strong"] = np.mean([z[k] for k in ["history", "raw_endpoint", "old512"]], 0)
    return z


def update(s, obs, cars, amount, tap, weight=8):
    acts = len(s)
    val = np.eye(acts)[obs].sum(1)
    if tap:
        same = np.equal.outer(cars, cars)
        per_car = val @ same
        norm = s @ same
        val = per_car * s / np.maximum(norm, 1e-8)
    return (s * weight + val) / (weight + amount)


def loss(p, chosen):
    a = -(np.log(p[:, chosen])).mean(0)
    b = top(p, 1)[:, chosen].mean(0)
    c = top(p, 3)[:, chosen].mean(0)
    return np.column_stack([a, b, c])


def coverage(d, p, cars):
    w, z = boot(d)
    reps = 128
    rng = np.random.default_rng(437)
    rows = defaultdict(list)
    for use, t in permutations(range(3), 2):
        agg = None
        for j, name in enumerate(d["names"]):
            src = (d["board"] == j) & (d["panel"] == use)
            valid = d["first"] >= 0
            ix = np.flatnonzero(src & valid)
            test = (d["board"] == j) & (d["panel"] == t) & valid
            ans = d["first"][test]
            assert len(ix) >= 3 and len(ans)
            candidate = cars[j]
            tokens = candidate // 9
            prior = strategies(p, t, j, len(candidate))
            base = prior["strong"].astype(float)
            # Ensure negligible odds assigned to all legal moves in log evaluations.
            base = 0.99 * base + 0.01 / len(base)
            selections = dict(base=base[None])
            for k in ["history", "raw_endpoint", "old512"]:
                selections[k] = (0.99 * prior[k] + 0.01 / len(base))[None]
            options = rng.random((reps, len(ix))).argsort(1)
            for b in (1, 3):
                obs = d["first"][ix[options[:, :b]]]
                selections[f"tap{b}"] = update(base, obs, tokens, b, True)
                selections[f"swipe{b}"] = update(base, obs, tokens, b, False)
                for lam in (4, 16):
                    selections[f"swipe{b}_lambda{lam}"] = update(
                        base, obs, tokens, b, False, lam
                    )
                fake = rng.choice(len(base), size=(reps, b), p=base / base.sum())
                selections[f"fake{b}"] = update(base, fake, tokens, b, False)
            scores = np.stack([loss(x, ans) for x in selections.values()], axis=1)
            worker = w[:, d["worker"][test]]
            worker /= worker.sum(1, keepdims=True)
            out = worker @ scores.reshape(len(scores), -1)
            if agg is None:
                agg = np.zeros_like(out)
            agg += out * z[:, j, None]
        one = agg.reshape(len(agg), len(selections), -1) / len(d["names"])
        for k, v in zip(selections, one.transpose(1, 0, 2)):
            rows[k].append(v)
    actual = {k: np.mean(x, axis=0) for k, x in rows.items()}
    keys = ["nll", "top1", "top3"]
    return dict(
        metrics=keys,
        values={k: v[0].tolist() for k, v in actual.items()},
        delta={
            name: {
                k: [interval(u) for u in (actual[name] - v).T]
                for k, v in actual.items()
            }
            for name in ["tap1", "swipe1", "tap3", "swipe3"]
        },
    )


def verification(d, p, cars):
    scores = defaultdict(lambda: defaultdict(float))
    reader = parse_model(d)
    for use, t in permutations(range(3), 2):
        for j, action in enumerate(cars):
            src = (d["board"] == j) & (d["panel"] == use)
            te = (d["board"] == j) & (d["panel"] == t)
            probs = strategies(p, t, j, len(action))
            for who, k in [("codex_best", 0), ("codex_typical", 1)]:
                probs[who] = (action == reader[j, k]).astype(float)
            for mode in ["first", "piece"]:
                opts = action // 9 if mode == "piece" else np.arange(len(action))
                codes = np.unique(opts)
                newp = {
                    k: np.array([pp[opts == v].sum() for v in codes])
                    for k, pp in probs.items()
                }
                guesses = {k: top(y, 1) for k, y in newp.items()}
                xx = d[mode][src]
                y = d[mode][te]
                num = np.array([(xx == k).sum() for k in codes])
                truth = np.array([(y == k).mean() for k in codes])
                for k in (2, 3, 5):
                    key = comb(num, k) / comb(src.sum(), k)
                    target = scores[mode + str(k)]
                    target["coverage"] += key.sum()
                    target["human"] += (truth * key).sum()
                    for label, guess in guesses.items():
                        target[label] += (guess * key).sum()
    for target in scores.values():
        total = target["coverage"]
        for k in target:
            target[k] /= max(total, 1e-7)
        target["coverage"] = total / (len(cars) * 6)
    return scores


def main():
    d = dict(np.load("trials.npz"))
    p = dict(np.load("players.npz"))
    cars = []
    for name in d["names"]:
        v = np.load("state/" + name + ".npz")["action"][0]
        cars.append(v[v >= 0])
    print(
        json.dumps(
            dict(coverage=coverage(d, p, cars), verification=verification(d, p, cars)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
