"""Re-evaluate offering the best cleanup suggestions with no human prescreen."""

from pathlib import Path
import sys, json, itertools
import numpy as np
from confirm.run import tables, predict, bootstrap, targets, score

ROOT = Path("..")


def result(stats):
    vals = {k: np.mean(v, 0) for k, v in stats.items()}
    arms = [k for k in vals if "point" in k or "bit" in k or "budget" in k]
    ctrl = [
        "base",
        "blend_base",
        "codex",
        "qwen",
        "confidence",
        "always_keep",
        "active1",
        "active3",
        "blend_point1",
        "blend_point3",
        "budget_point1",
        "budget_bit1",
    ]
    out = {}
    for name in arms:
        if len(vals[name]) <= 1:
            continue
        out[name] = {}
        for k in ctrl:
            if k == name or k not in vals:
                continue
            v = vals[name] - vals[k]
            out[name][k] = np.vstack(
                [v[0], np.quantile(v[1:], [0.025, 0.975], axis=0)]
            ).T.tolist()
    return dict(scores={k: v[0].tolist() for k, v in vals.items()}, diff=out)


def fixed_budget(scores, baseline, cost):
    """Request 1 vote on 3/4 of photos or 3 on 1/4 of photos, nearest cutoff."""
    n = len(baseline[0])
    quota = 3 * (n // 4)
    order = np.argsort(-baseline[0, :, 0], kind="stable")
    center = np.abs(np.arange(n) - (n - 1) / 2)
    ix = order[np.argsort(center, kind="stable")[: quota // cost]]
    est = np.broadcast_to(baseline, scores.shape).copy()
    est[:, ix] = scores[:, ix]
    return est


def alternatives(raw, idx, budget=True):
    val = {k: v[:, idx] for k, v in raw.items() if "paint" not in k}
    for name, a in [("keep", [0.0, 1.0]), ("propose", [1.0, 0.0])]:
        val["always_" + name] = np.broadcast_to(a, val["confidence"].shape)
    if budget:
        for kind in ("point", "bit"):
            for amount in (1, 3):
                label = kind + str(amount)
                val["budget_" + label] = fixed_budget(
                    val["blend_" + label], val["blend_base"], amount
                )
    return val


def predict_standard(new, old):
    for t in (4, 5):
        yield t, new, predict(old, new, False, t)


def mixed_models(new, old):
    for later, early in itertools.product((1, 2, 3), (4, 5)):
        other = next(v for v in (1, 2, 3) if v != later)
        records = []
        for row in new:
            f = row["panel"]
            changed = dict(f)
            if len(f[4]["workers"]):
                changed[later] = f[early]
                changed[other] = f[9 - early]
            records.append(dict(row, panel=changed))
        yield later, records, predict(old, records, False, later)


def stats_for(old, new, kind, nboot):
    audit = json.load(open("audit.json"))
    label = (
        np.array([audit["marks"][r["id"]]["screen"] for r in new])
        if kind == "raw"
        else np.array([len(r["panel"][0]["workers"]) > 0 for r in new])
    )
    outcomes = {}
    extra = {}
    predictions = (
        predict_standard(new, old) if kind == "raw" else mixed_models(new, old)
    )
    ws, _ = bootstrap(new, nboot)
    seen_before = (
        np.array([audit["marks"][r["id"]]["old"] for r in new])
        if kind == "raw"
        else np.zeros(len(new), bool)
    )
    for t, records, raw in predictions:
        y = targets(records, t, ws)
        all_ix = np.arange(len(records))
        cond = {"all": all_ix}
        if kind == "raw":
            score0 = raw["blend_base"][0, :, 0]
            top = np.argsort(-score0, kind="stable")[: len(score0) // 2]
            cond["model_screen"] = np.sort(top)
            cond["previously_unused"] = all_ix[~seen_before]
        for key, ix in cond.items():
            newp = [records[i] for i in ix]
            _, weights = bootstrap(newp, nboot)
            proposal = alternatives(raw, ix, key != "previously_unused")
            val = outcomes.setdefault(key, {})
            extra[key] = dict(
                n=len(ix), would_have_passed_human_screen=int(label[ix].sum())
            )
            for name, v in proposal.items():
                val.setdefault(name, []).append(score(v, y[:, ix], weights))
    return {k: dict(result(v), **extra[k]) for k, v in outcomes.items()}


def check_disjoint(old, new):
    before = {w for r in old for k in [1, 2, 3] for w in r["panel"][k]["workers"]}
    test = {w for r in new for k in [4, 5] for w in r["panel"][k]["workers"]}
    assert not before & test
    a = {w for r in new for w in r["panel"][4]["workers"]}
    b = {w for r in new for w in r["panel"][5]["workers"]}
    assert not a & b
    return [len(a), len(b)]


def run(nboot, collection):
    old = tables(ROOT, False)
    out = dict(metrics=["top_half_hit", "offer_versus_keep"])
    if collection == "raw":
        new = tables(Path("."), True)
        eligible = set(json.load(open("audit.json"))["source"])
        old = [v for v in old if v["id"] in eligible]
        assert len(old) == 205
        out["worker_count"] = check_disjoint(old, new)
    else:
        new = tables(ROOT / "confirm", True)
    out["selection"] = stats_for(old, new, collection, nboot)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
