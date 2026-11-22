"""Calculate matched marginal label utility, verification and selection outcomes."""

from collections import defaultdict

import numpy as np

from fit import groups
from trial import ROLES, roles


def interval(prompt, values):
    ids, ix = np.unique(prompt, return_inverse=True)
    point = float(values.mean())
    if len(ids) < 5:
        return {
            "point": point,
            "by_prompt": {str(i): float(values[prompt == i].mean()) for i in ids},
        }
    k = len(ids)
    rng = np.random.default_rng(4681)
    sample = rng.integers(0, k, (5000, k))
    total = np.bincount(ix, weights=values)
    count = np.bincount(ix)
    boot = total[sample].sum(1) / count[sample].sum(1)
    return {"point": point, "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def loss(pred, y):
    return {
        "brier": y * (1 - pred) ** 2 + (1 - y) * pred**2,
        "hit": np.where(pred > 0.5, y, np.where(pred < 0.5, 1 - y, 0.5)),
    }


def gate(d, observe):
    r = roles(d)
    first = {}
    prior = np.empty(len(d["id"]))
    for train, test in groups(d, False):
        for k in np.unique(d["prompt_id"][test]):
            donor = train & (d["prompt_id"] == k)
            prior[test & (d["prompt_id"] == k)] = (
                d["a"][donor].mean() if donor.any() else 0.5
            )
    pred = {
        "calibrated": d["first_calc"][:, None] > 0.5,
        "human": r["qa"],
        "qwen": (d["qa_p"][:, None] > 0.5),
        "always_no": 0,
        "always_yes": 1,
        "text_only": (prior[:, None] > 0.5),
    }
    if observe in ("codex", "plus"):
        pred["codex"] = d["codex_a"][:, None]
    if observe == "plus":
        pred["binary_qwen"] = d["pa"][:, None] > 0.5
    for k, v in pred.items():
        ok = v == r["pa"]
        first[k] = {
            "pass": float(ok[r["ready"]].mean()),
            "hits": int(ok[r["ready"]].sum()),
        }
        for val in (0, 1):
            fit = r["pa"] == val
            first[k][str(val)] = float(ok[fit].mean()) if fit.any() else None
    first["positive"] = int((r["pa"] == 1).sum())
    first["n_valid"] = int(r["ready"].sum())
    first["n_all"] = int(r["ready"].size)
    return first


def score(d, before, after, observer, existing):
    r = roles(d)
    y = r["target"]
    p = {
        "auto": before,
        "gated": np.where(r["pass"], after, before),
        "ungated": after,
        "raw_vote": r["qb"],
        "qwen": d["qb_p"][:, None],
        "always_no": 0.0,
        "copy_check": r["pa"],
        "old_b": r["pb"],
        "vote_mean3": (2 * r["pb"] + r["qb"]) / 3,
    }
    if existing:
        votes = r["pb"]
        old = np.where(votes == 0.5, before, votes)
        majority = np.where(votes == 0.5, r["qb"], votes)
        p.update(
            {"old_majority": old, "gated_majority": np.where(r["pass"], majority, old)}
        )
    if observer in ("codex", "plus"):
        p["codex"] = d["codex_b"][:, None]
    if observer in ("codex", "plus"):
        p["binary_qwen"] = d["pb"][:, None]
    scores = {k: loss(a, y) for k, a in p.items()}
    output = {
        "images": len(y),
        "questions": len(set(d["prompt_id"])),
        "known_fraction": r["ready"].mean(),
        "accepted_fraction": r["pass"].mean(),
        "rate": {},
        "delta": {},
    }
    for k, vals in scores.items():
        output["rate"][k] = {m: float(v.mean()) for m, v in vals.items()}
    for k, vote in p.items():
        picked = (np.asarray(vote) > 0.5).astype(float) + 0.5 * (
            np.asarray(vote) == 0.5
        )
        tp = (picked * y).sum()
        tn = ((1 - picked) * (1 - y)).sum()
        output["rate"][k]["bal_acc"] = (
            float(0.5 * (tp / y.sum() + tn / (1 - y).sum()))
            if y.sum() > 0 and (1 - y).sum() > 0
            else None
        )
    for a, b in [("gated", "auto"), ("ungated", "auto"), ("gated", "ungated")] + (
        [("gated_majority", "old_majority")] if existing else []
    ):
        diffs = {}
        for m in scores[b]:
            delta = scores[a][m] - scores[b][m]
            diffs[m] = interval(d["prompt_id"], delta.mean(1))
            diffs[m]["accepted_only"] = delta[r["pass"]].mean()
            diffs[m]["known_yes"] = (
                delta[r["pa"] == 1].mean() if np.any(r["pa"] == 1) else None
            )
        output["delta"][a + " minus " + b] = diffs
    return output


def assignment(ids, rng):
    # A person used as a reference for any of the five competing images is
    # reserved for evaluation throughout this competition. Sample feasible
    # binary assignments, then uniformly select the new rater from the rest.
    width = int(ids.max()) + 1
    reference = rng.random((16384, width)) < 0.4
    mask = reference[:, ids]
    valid = mask[(mask.sum(-1) == 2).all(1)]
    if not len(valid):
        raise ValueError("No common reference split across these five images")
    codes = valid[rng.integers(len(valid), size=500)] @ (1 << np.arange(5))
    lookup = np.zeros((32, 3), int)
    mapped = (1 << ROLES[:, 3:]).sum(1)
    for code in np.unique(mapped):
        lookup[code] = np.flatnonzero(mapped == code)
    return lookup[codes, rng.integers(0, 3, size=codes.shape)]


def decide(d, p0, p1, prompt_breakdown=False):
    r = roles(d)
    block = defaultdict(list)
    for j, (m, k) in enumerate(zip(d["model"], d["prompt_id"], strict=True)):
        block[m, k].append(j)
    sets = [v for v in block.values() if len(v) == 5]
    if not sets:
        return {}
    rng = np.random.default_rng(499)
    res = []
    g = []
    kinds = []
    fam = []
    for keys in sets:
        k = np.array(keys)
        # common random partition for all methods; fixed response per assigned
        # role on each image. Leader selected without inspecting evaluation labels.
        roles_idx = assignment(d["user"][k], rng)

        def draw(a, k=k, roles_idx=roles_idx):
            return a[k, roles_idx]

        prob = draw(p0)
        new = draw(p1)
        leader = np.argmax(prob, axis=1)
        row = np.arange(len(leader))
        allowed = draw(r["pass"])[row, leader]
        gated = prob.copy()
        gated[row, leader] = np.where(allowed, new[row, leader], prob[row, leader])
        single = prob.copy()
        single[row, leader] = new[row, leader]
        val = {}
        for name, sel in [
            ("prior", leader),
            ("gated", gated.argmax(1)),
            ("one_binary", single.argmax(1)),
        ]:
            val[name + "_fraction"] = draw(r["target"])[row, sel].mean()
            val[name + "_both"] = draw(r["joint"])[row, sel].mean()
            val[name + "_flip"] = np.mean(sel != leader)
        val["attempts"] = draw(r["ready"])[row, leader].mean()
        val["accept"] = allowed.mean()
        res.append(val)
        g.append(d["prompt_id"][k[0]])
        kinds.append(d["kind"][k[0]])
        fam.append(d["family"][k[0]])
    if prompt_breakdown:
        return [(prompt, result) for prompt, result in zip(g, res, strict=True)]
    result = {}
    g = np.array(g)
    masks = {"all": np.ones(len(g), bool)}
    masks.update({kind: np.asarray(kinds) == kind for kind in sorted(set(kinds))})
    masks.update({family: np.asarray(fam) == family for family in sorted(set(fam))})
    for k, mask in masks.items():
        table = {name: np.array([t[name] for t in res])[mask] for name in res[0]}
        one = {
            "sets": int(mask.sum()),
            "scores": {name: v.mean() for name, v in table.items()},
        }
        for mode in ["gated", "one_binary"]:
            for metric in ["fraction", "both"]:
                one[mode + "_" + metric] = interval(
                    g[mask], table[mode + "_" + metric] - table["prior_" + metric]
                )
        result[k] = one
    return result
