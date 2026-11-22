"""Prompt-cluster intervals and worker sensitivity for preference labeling."""

import numpy as np
from common import bands_for, interval, pack
from design import tags

BASES = [
    "mean",
    "answers",
    "replicate",
    "codex",
    "phyjudge",
    "qwen",
    "time_answers",
    "time_phyjudge",
    "swap_replicate",
    "swap_phyjudge",
    "swap_answers",
    "drop",
    "external",
    "larger",
    "selected",
    "stack_all",
    "stack_matched",
    "stack_discovery",
    "ridge_all",
    "shuffle",
]
EFFECTS = [("two", m) for m in BASES]
EFFECTS.extend(
    (m, "mean")
    for m in (
        "one",
        "two_binary",
        "two_tertiary",
        "full_human",
        "two_persistence",
        "two_SA",
    )
)
EFFECTS.extend([("two_external", "external"), ("two_fresh", "answers"), ("two", "one")])
EFFECTS.extend(
    (m + "_human", m) for m in ("stack_matched", "stack_discovery", "ridge_matched")
)
EFFECTS.extend(
    (m + "_human", "stack_all")
    for m in ("stack_matched", "stack_discovery", "ridge_matched")
)


def report(study, fields=None):
    y = study.by_case
    c = tags(study.rows)
    res = {"diagnostics": study.diagnostics, "subsets": {}}
    for subset, ix in study.masks.items():
        if not np.any(ix):
            continue
        if fields is not None and subset not in fields:
            continue
        bands = bands_for(c[ix])
        compare = {}
        out = {
            "n": int(ix.sum()),
            "n_groups": len(set(c[ix])),
            "agreement": {},
            "quality": {},
            "contrasts": compare,
        }
        for name, v in y.items():
            out["agreement"][name] = round(float(v[ix, 0].mean()), 5)
            out["quality"][name] = round(float(v[ix, 1].mean()), 5)
        for m, b in EFFECTS:
            delta = y[m][ix, :2] - y[b][ix, :2]
            compare[m + "−" + b] = [interval(bands, d) for d in delta.T]
        res["subsets"][subset] = out
    b = bands_for(c)
    d = y["two"][:, 0] - y["mean"][:, 0]
    comparisons = {}
    for name, vs in [("low", "high"), ("disagree", "other")]:
        p, q = study.masks[name], study.masks[vs]
        if min(p.sum(), q.sum()) < 8:
            continue
        sums = np.column_stack((p, q)).astype(float)
        avg = b @ (sums * d[:, None])
        totals = b @ sums
        idx = np.all(totals > 0, axis=1)
        lhs, rhs = (avg[idx] / totals[idx]).T
        comparisons[name] = pack(d[p].mean() - d[q].mean(), lhs - rhs)
    res["interaction"] = comparisons
    return res


def marginal(study):
    rows = {}
    for pop in ("all", "ltx", "cosmos"):
        if pop not in study.masks:
            continue
        sel = study.masks[pop]
        rows[pop] = {}
        for k in (
            "mean",
            "two",
            "one",
            "two_binary",
            "two_tertiary",
            "answers",
            "phyjudge",
            "stack_all",
            "full_human",
            "stack_matched_human",
        ):
            allv = study.by_case[k][sel]
            _, _, fraction, agree, correct, error, undecided = allv.mean(0)
            assert np.isclose(correct + error + undecided, fraction)
            out = {"coverage": round(fraction, 5)}
            if fraction:
                for name, val in [
                    ("agreement", agree),
                    ("correct", correct),
                    ("wrong", error),
                    ("indecisive", undecided),
                ]:
                    out[name] = round(val / fraction, 5)
            rows[pop][k] = out
    return rows


def worker_intervals(study):
    # Positive multiplier sensitivity for shared workers across comparison roles and prompts.
    # Each observed role assignment receives one multiplier per respondent and one per prompt.
    # Normalize within each pair to preserve equal pair weighting for the estimand.
    obs = study.obs
    assert all(len(set(p)) == 4 for p in obs.users)
    stats = study.stats
    ix = obs.ids
    full = np.stack(
        [(stats["two"] - stats[b])[:, 0] for b in ["mean", "answers", "stack_all"]], 1
    )
    unique, groups = np.unique(tags(study.rows), return_inverse=True)
    rng = np.random.default_rng(63149)
    draws = []
    weighted = []
    for j in range(2000):
        role = rng.exponential(size=(obs.users.max() + 1))
        pair = rng.exponential(size=len(unique))[groups]
        mult = obs.weight * role[obs.users].prod(axis=1)
        mass = np.bincount(ix, weights=mult, minlength=study.n)
        fixed = mult / mass[ix] * pair[ix]
        draws.append(fixed @ full / fixed.sum())
        # Let worker weights also shift how much each pair contributes in this sensitivity.
        vary = mult * pair[ix]
        weighted.append(vary @ full / vary.sum())
    units = {k: {} for k in ["pair_normalized", "jointly_weighted"]}
    for label, raw in zip(units, [draws, weighted]):
        for name, x in zip(["mean", "answers", "stack_all"], np.array(raw).T):
            point = (study.by_case["two"] - study.by_case[name])[:, 0].mean()
            units[label][name] = pack(point, x)
    return units
