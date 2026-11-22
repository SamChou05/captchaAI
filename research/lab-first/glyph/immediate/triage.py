"""One-glyph Bayesian review, decisions and exact expectations under assumed noise."""

import numpy as np

from metrics import confusion, correct, forced, gain


def branches(p, se=1, sp=1, cost=1):
    # cost means cost of false release relative to false hold.
    # For a 'defective glyph' reply, weight C/O by false-positive rate and T by sensitivity.
    pos = p * np.array([1 - sp, se, 1 - sp])
    neg = p - pos

    def decide(v):
        hold = v[:, 0]
        release = (v[:, 1] + v[:, 2]) * cost
        return hold < release, np.minimum(hold, release)

    base, pre = decide(p)
    yes, py = decide(pos)
    no, pn = decide(neg)
    v = np.maximum(0.0, pre - py - pn)
    return base, yes, no, v


def expected(top, yes, no, se, sp):
    p = np.where(top, se, 1 - sp)
    return p * yes + (1 - p) * no


def sample(fold, value, budget):
    # Independent quotas within each held-out fold ensure cross-fold rankings
    # cannot leak labels through the training sets of other folds.
    quota = np.bincount(fold) * budget / len(fold)
    num = np.floor(quota).astype(int)
    remainder = int(budget - num.sum())
    num[np.argsort(num - quota, kind="stable")[:remainder]] += 1
    use = np.zeros(len(fold), bool)
    random = np.zeros(len(fold))
    for f, limit in enumerate(num):
        potential = np.flatnonzero((fold == f) & (value > 1e-12))
        selected = potential[np.argsort(-value[potential], kind="stable")[:limit]]
        use[selected] = True
        if len(potential):
            random[potential] = len(selected) / len(potential)
    return use, random


def focus(d, p, w, readers):
    gt, top = d["defect"], d["top"]
    fold = d["fold"]
    base, yes, no, value = branches(p)
    ideal = np.where(top, yes, no)
    inverted = np.where(top, no, yes)
    result = {}
    for budget in [32, 64, 128, len(gt)]:
        gate, rand = sample(fold, value, budget)
        hit = np.where(gate, ideal, base)
        good = correct(gt[gate], ideal[gate]).sum()
        bad = correct(gt[gate], inverted[gate]).sum()
        original = (gt[gate] == base[gate]).sum()
        assert np.all(yes[gate] != no[gate])
        v = dict(
            count=int(gate.sum()),
            n_groups=len(np.unique(d["group"][gate])),
            perfect=confusion(gt, hit, base),
            accuracy_gain=gain(w, gt, hit, base),
            random_actionable=confusion(gt, rand * ideal + (1 - rand) * base, base),
            base_errors_among_asked=int(gate.sum() - original),
            residual_only=int(np.sum(gate & gt & ~top)),
            break_even=float((original - bad) / (good - bad)) if good > bad else None,
            errors_sufficient_to_erase=int(max(0, good - original)),
            symmetric={},
        )
        for a in [0.8, 0.9, 0.95, 0.99]:
            score = np.where(gate, a * ideal + (1 - a) * inverted, base)
            v["symmetric"][str(a)] = confusion(gt, score, base)
        v["model_responses"] = {}
        for name, obs in readers.items():
            est = forced(obs, base)
            hold = np.where(gate, np.where(est, yes, no), base)
            # Unsure retains the automatic decision.
            hold = np.where(obs == 0.5, base, hold)
            miss = np.sum(gate & (est != top))
            v["model_responses"][name] = dict(
                **confusion(gt, hold, base),
                top_misses=int(miss),
                unsure=int((gate & (obs == 0.5)).sum()),
            )
        result[budget] = v
    return result


def noise(d, p, w, cost=1):
    gt = d["defect"]
    ans = {}
    for se, sp in [
        (1, 1),
        (0.99, 0.99),
        (0.95, 0.95),
        (0.9, 0.9),
        (0.8, 0.8),
        (0.7, 0.7),
        (0.9, 0.99),
        (0.99, 0.9),
    ]:
        base, yes, no, info = branches(p, se, sp, cost)
        v = expected(d["top"], yes, no, se, sp)
        budgets = {}
        for budget in [32, 64, 128, len(gt)]:
            i, _ = sample(d["fold"], info, budget)
            reply = np.where(i, v, base)
            out = confusion(gt, reply, base)
            out.update(
                reviews=int(i.sum()),
                loss=out["fn"] * cost + out["fp"],
                gain=gain(w, gt, reply, base),
            )
            budgets[budget] = out
        ans[f"{se}/{sp}"] = budgets
    return ans
