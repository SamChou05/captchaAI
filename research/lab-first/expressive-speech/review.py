"""Reviewing the current synthesis candidates and checking high-consensus keys."""

import itertools, json, sys
import numpy as np
from scipy.special import comb
from study import (
    pooled,
    kernels,
    panels,
    select,
    requested,
    counts,
    fit,
    norm,
    teachers,
    conditions,
    choose,
    aggregate,
    boot_data,
    interval,
)


def historical(d):
    k = kernels(d)["audio"]
    p, _ = pooled(d)
    seen = d["sentence"]

    def train(tr, te):
        return norm(fit(k, tr, te, p[tr]))

    baseline = np.empty_like(p)
    inners = {}
    for s in sorted(set(seen)):
        tr = np.flatnonzero(seen != s)
        te = np.flatnonzero(seen == s)
        baseline[te] = train(tr, te)
        inner = np.zeros_like(p)
        for other in sorted(set(seen[tr])):
            part = np.flatnonzero(seen == other)
            fitrows = np.flatnonzero((seen != s) & (seen != other))
            inner[part] = train(fitrows, part)
        inners[s] = inner
    return baseline, inners


def weights(d, inners, groups=None):
    a, b = panels(d)
    labels = counts(a)
    n = labels.sum(1)
    q = requested(norm(labels), d)
    v = q * (1 - q) * n / np.maximum(n - 1, 1)
    w = np.zeros((len(q), 3))
    for s, pp in inners.items():
        residual = q - requested(pp, d)
        hold = d["sentence"] == s
        if groups is None:
            extra = (residual[~hold] ** 2).mean() - (v[~hold] / n[~hold]).mean()
        else:
            idx = groups[~hold[groups[:, 0]]]
            extra = residual[idx].var(axis=1, ddof=1).mean() - (v[idx] / n[idx]).mean()
        extra = max(extra, 0)
        noise = v[~hold].mean()
        w[hold] = extra / (extra + noise / np.arange(1, 4) + 1e-10)
    return w


def fresh_weights(prior, q, w):
    one = np.zeros_like(prior)
    each = np.zeros_like(prior)
    size = prior.shape[1]
    for j in range(size):
        for used in [0, 1]:
            new = prior.copy()
            new[:, j] += (used - new[:, j]) * w[:, j]
            chance = q[:, j] if used else 1 - q[:, j]
            one += choose(new) * chance[:, None] / size
    for obs in itertools.product([0, 1], repeat=size):
        used = np.array(obs)
        chance = np.where(used, q, 1 - q).prod(-1)
        new = prior + (used - prior) * w
        each += choose(new) * chance[:, None]
    return one, each


def selection(d, baseline, inners):
    a, b = pooled(d)
    q = requested(a, d)
    prior = requested(baseline, d)
    rates, frequency = boot_data(d)
    results = {}
    for task in ["sample", "degree"]:
        gs = conditions(d, task)
        w = weights(d, inners, gs)[:, 0]
        base = choose(prior[gs])
        decision = {"original": base}
        decision["one"], decision["each"] = fresh_weights(prior[gs], q[gs], w[gs])
        decision["fixed_one"], decision["fixed_each"] = fresh_weights(
            prior[gs], q[gs], np.full(gs.shape, 0.2)
        )
        decision["all_donors"] = choose(q[gs])
        for t, m in teachers(d).items():
            decision[t] = choose(requested(m, d)[gs])
        use = {k: aggregate(rates, frequency, gs, m) for k, m in decision.items()}
        results[task] = dict(
            mean_weight=w.mean(),
            utility={k: float(v[0]) for k, v in use.items()},
            gain={k: interval(v - use["original"]) for k, v in use.items()},
        )
        # Which choices actually move? Estimate under independent votes, resolving ties uniformly.
        results[task]["switch_each"] = float(
            (1 - (decision["each"] * base).sum(1)).mean()
        )
    return results


def reliability(d, baseline):
    a, b = panels(d)
    observed = counts(a)
    truth = norm(counts(b))
    models = {k: p.argmax(1) for k, p in teachers(d).items()}
    models.update(neutral=np.full(len(a), 4), history=baseline.argmax(1))
    res = {}
    for k in (1, 2, 3, 5):
        prob = comb(observed, k) / np.maximum(
            comb(observed.sum(1, keepdims=True), k), 1
        )
        for nc in (4, 5):
            prob0 = prob.copy()
            prob0[:, nc:] = 0
            total = prob0.sum()
            if total < 0.1:
                continue
            record = dict(coverage=total / len(a), human=(prob0 * truth).sum() / total)
            record.update(
                {
                    name: prob0[np.arange(len(a)), m].sum() / total
                    for name, m in models.items()
                }
            )
            for name, pp in dict(teachers(d), history=baseline).items():
                m = pp[:, :nc].argmax(1)
                record[name + "_eligible"] = prob0[np.arange(len(a)), m].sum() / total
            record["neutral_key"] = prob0[:, 4].sum() / total
            res[f"{k}agree_{nc}classes"] = record
    target = d["intent"]
    res["request"] = dict(
        human=requested(truth, d).mean(),
        **{k: np.mean(z == target) for k, z in models.items()},
    )
    # A binary response to the displayed target is a retrospective reduction of seven-way ratings.
    n = observed.sum(1)
    y = requested(truth, d)
    ac = requested(observed, d)
    matches = {k: requested(p, d) > 0.5 for k, p in teachers(d).items()}
    matches["history"] = requested(baseline, d) > 0.5
    matches["reject_all"] = np.zeros(len(matches["history"]), bool)
    for k in (2, 3):
        pos = comb(ac, k) / np.maximum(comb(n, k), 1)
        neg = comb(n - ac, k) / np.maximum(comb(n, k), 1)
        tot = pos.sum() + neg.sum()
        res[f"binary_{k}"] = dict(
            coverage=tot / len(pos),
            yes_share=pos.sum() / tot,
            human=np.sum(y * pos + (1 - y) * neg) / tot,
            **{name: np.where(m, pos, neg).sum() / tot for name, m in matches.items()},
        )
    return res


def after_key(d, baseline, inners):
    """Marginal probability fit from third response after two agreed; test listeners independent."""
    tr, _ = panels(d)
    labels = counts(tr)
    n = labels.sum(1)
    prior = requested(baseline, d)
    goal = np.eye(7)[d["intent"]]
    actual = requested(pooled(d)[1], d)
    wt = weights(d, inners)
    prob = comb(labels, 2) / np.maximum(comb(n[:, None], 2), 1)
    prob[n < 3] = 0
    prob[:, 5:] = 0
    scores = {}
    auto = teachers(d)["ensemble"].argmax(1)
    history = baseline.argmax(1)
    for mode in ["all", "opposite_models", "history_miss", "both_miss"]:
        keyp = prob.copy()
        if mode == "opposite_models":
            keyp[auto == history] = 0
        if mode in ["history_miss", "both_miss"]:
            keyp[np.arange(len(auto)), history] = 0
        if mode == "both_miss":
            keyp[np.arange(len(auto)), auto] = 0
        third_hit = (requested(labels, d)[:, None] - 2 * goal) / np.maximum(
            n[:, None] - 2, 1
        )
        third_hit = third_hit.clip(0, 1)
        before = prior[:, None] + wt[:, 1, None] * (goal - prior[:, None])
        after0 = prior[:, None] + wt[:, 2, None] * (2 * goal / 3 - prior[:, None])
        after1 = after0 + wt[:, 2, None] / 3
        agree = prior[:, None] + wt[:, 2, None] * (goal - prior[:, None])
        err = lambda x: (
            (x - actual[:, None]) ** 2 + actual[:, None] * (1 - actual[:, None])
        )
        before_err = err(before)
        after_err = err(after1) * third_hit + err(after0) * (1 - third_hit)
        third_agree = ((labels - 2) / np.maximum(n[:, None] - 2, 1)).clip(0, 1)
        accepted = keyp * third_agree
        avg = lambda x, w: (x * w).sum() / max(w.sum(), 1e-12)
        scores[mode] = dict(
            coverage=keyp.sum() / len(tr),
            third_match=avg(third_agree, keyp),
            later_match=avg(pooled(d)[1], keyp),
            brier_before=avg(before_err, keyp),
            improvement=avg(before_err - after_err, keyp),
            accepted_coverage=accepted.sum() / len(tr),
            accepted_gain=avg(before_err - err(agree), accepted),
        )
    return scores


def run(d):
    base, inner = historical(d)
    return dict(
        selection=selection(d, base, inner),
        reliability=reliability(d, base),
        key=after_key(d, base, inner),
    )


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    res = {m: run(select(d, d["model"] == m)) for m in np.unique(d["model"])}
    print(json.dumps(res, indent=2, allow_nan=False))
