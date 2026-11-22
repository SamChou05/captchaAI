"""Exploratory controls for immediate release and automatic calibration."""

from pathlib import Path

import numpy as np

from data import load, primary, reader
from embeddings import enrich
from metrics import boot, confusion, gain
from model import joint
from run import binary, prob, save
from triage import branches, noise, sample


def ordered(score, ix, count):
    ids = np.flatnonzero(ix)
    return ids[np.argsort(-score[ids], kind="stable")[:count]]


def veto(d, p, w, readers):
    base = p[:, 0] < 0.5
    gt = d["defect"]
    top = d["top"]
    fold = d["fold"]
    out = {}
    for budget in [8, 16, 32, 64, 128, 281]:
        priority = np.where(base, 0, p[:, 1])
        i, _ = sample(fold, priority, budget)
        reviewed = base | (i & top)
        # Equal release volume within fold, where comparison uses automatic
        # risk over *all* would-be releases regardless of review selection.
        same = base.copy()
        for f in range(4):
            n = np.sum((fold == f) & ~base & reviewed)
            selected = ordered(1 - p[:, 0], (fold == f) & ~base, n)
            same[selected] = True
        v = dict(
            reviews=int(i.sum()),
            perfect=confusion(gt, reviewed, base),
            matched_volume=confusion(gt, same, base),
            gain_vs_matched=gain(w, gt, reviewed, same),
        )
        v["models"] = {
            k: confusion(gt, base | (i & (r > 0.5)), base) for k, r in readers.items()
        }
        v["noise"] = {}
        for se, sp in [(0.9, 0.9), (0.9, 0.95), (0.9, 0.99)]:
            decision = np.where(i, np.where(top, se, 1 - sp), base)
            v["noise"][f"{se}/{sp}"] = confusion(gt, decision, base)
        out[budget] = v
    return out


def fixed_volume(d, p):
    q = prob(p, d["top"])
    _, _, _, value = branches(p)
    result = {}
    for acceptance in [0.2, 0.3, 0.4]:
        status = {}
        for b in [0, 32, 64, 281]:
            used, _ = sample(d["fold"], value, b)
            pub = np.where(used, 1 - q, p[:, 0])
            n = 0
            errors = 0
            for f in range(4):
                ix = d["fold"] == f
                cases = ordered(pub, ix, round(int(ix.sum()) * acceptance))
                n += len(cases)
                errors += int(np.sum(d["defect"][cases]))
            status[b] = dict(released=n, defective=errors)
        result[acceptance] = status
    return result


def post_review(d, p, other, scores, w):
    base = p[:, 0] < 0.5
    gt = d["defect"]
    _, _, _, v = branches(p)
    wave = dict(
        vendor=d["top"] | (d["flags"] > 1),
        top_label=d["top"],
        score_update=prob(scores, d["top"]) > 0.5,
        rich_update=prob(other, d["top"]) > 0.5,
    )
    result = {}
    for b in [32, 64, 128, 281]:
        i, _ = sample(d["fold"], v, b)
        if b == 281:
            i[:] = True
        items = {}
        for tag, reply in wave.items():
            hit = np.where(i, reply, base)
            items[tag] = dict(**confusion(gt, hit, base), gain=gain(w, gt, hit, base))
        result[b] = items
    return result


def concentration(d, p, w, readers):
    # A high overall sensitivity/specificity can conceal correlated errors on
    # the most ambiguous crops. Put label flips on machine mistakes first.
    base, yes, no, v = branches(p)
    gt = d["defect"]
    top = d["top"]
    result = {}
    for b in [32, 64, 128]:
        i, _ = sample(d["fold"], v, b)
        thresholds = {}
        for name, vote in readers.items():
            fail = (vote > 0.5) != top
            tests = {}
            for acc in [0.9, 0.95, 0.98]:
                err = (1 - acc) * len(fail)
                a = min(err / fail.sum(), 1)
                r = np.maximum(0, (err - fail.sum()) / (~fail).sum())
                prob = np.where(fail, a, r)
                eff = 1 - prob[i].mean()
                pos = np.where(top, 1 - prob, prob)
                pred = np.where(i, yes * pos + no * (1 - pos), base)
                tests[acc] = dict(
                    selected_accuracy=float(eff), **confusion(gt, pred, base)
                )
            thresholds[name] = tests
        result[b] = thresholds
    return result


def main():
    d = load(True)
    gt = d["defect"]
    w = boot(d["group"])
    a = d["blind"]
    b = reader(d["sample"][d["starts"]], Path("informed.csv"))
    avg = (a + b) * 0.5
    readers = dict(independent=a, informed=b, ensemble=avg)
    orig = primary(d)
    rich = enrich(d)
    heads = {}
    result = {}
    for name, mean in [("scores", None), ("independent", a), ("ensemble", avg)]:
        d["blind"] = mean
        models, weights = joint(d, mean is not None, rich)
        heads[name] = p = models["stack"]
        result[name] = dict(
            auto=binary(gt, 1 - p[:, 0]),
            review=binary(gt, prob(p, d["top"])),
            gain=gain(w, gt, prob(p, d["top"]) > 0.5, p[:, 0] < 0.5),
            arms={
                m: dict(
                    auto=binary(gt, 1 - pr[:, 0]), review=binary(gt, prob(pr, d["top"]))
                )
                for m, pr in models.items()
            },
        )
    np.savez_compressed("results/rich_predictions.npz", **heads)
    p = orig["ensemble"]
    scores = orig["scores"]
    save(
        "results/extension.json",
        dict(
            rich=result,
            veto=veto(d, p, w, readers),
            volume=fixed_volume(d, p),
            post_review=post_review(d, p, heads["scores"], scores, w),
            concentration=concentration(d, p, w, readers),
        ),
    )
    save("results/cost.json", noise(d, p, w, cost=3))


if __name__ == "__main__":
    main()
