"""Out-of-family logistic calibration with a held-out two-person rating as target."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from trial import ROLES, roles


def peak(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4)) / 3


def design(d, regime, observer, extra):
    n = len(d["a"])
    v = roles(d)
    # Occupied positions in every original questionnaire can be included in
    # the realistic baseline; remain hidden for a newly added question.
    before = v["pa"]
    kinds = np.stack(
        [d["kind"] == k for k in ("color", "whole", "broken", "other")], axis=-1
    )
    const = [
        np.ones(n),
        peak(d["qa_p"]),
        peak(d["qb_p"]),
        peak(d["if_a0"]),
        peak(d["if_a1"]),
    ]
    d["qa_p"]
    bb = d["qb_p"]
    if observer in ("codex", "plus"):
        const.extend([d["codex_a"], d["codex_b"], peak(d["pb"])])
    if observer == "plus":
        const.append(peak(d["pa"]))
    question, code = np.unique(
        np.char.add(d["first"], d["second"]), return_inverse=True
    )
    fixed = np.column_stack(
        [*const, kinds, np.eye(len(question))[code], kinds * peak(bb)[:, None]]
    )
    variable = [
        before,
        abs(before - 0.5),
        before * peak(d["if_a1"])[:, None],
        (1 - before) * peak(d["if_a0"])[:, None],
    ]
    for j in range(4):
        variable.append(kinds[:, j, None] * before)
    if regime == "existing":
        b = v["pb"]
        variable.extend([2 * b - 1, abs(b - 0.5), (2 * b - 1) * before])
        for j in range(4):
            variable.append(kinds[:, j, None] * (2 * b - 1))
        context = d["context"][:, ROLES[:, :2]].mean(axis=2)
        variable.extend(list(context.transpose(2, 0, 1)))
    if extra in ("pass", "both"):
        c = 2 * v["qa"] - 1
        variable.append(c)
        for j in range(4):
            variable.append(kinds[:, j, None] * c)
    if extra is True or extra == "both":
        y = 2 * v["qb"] - 1
        variable.append(y)
        for j in range(4):
            variable.append(kinds[:, j, None] * y)
    return fixed, np.stack(variable, axis=-1)


def groups(d, strict):
    for family in np.unique(d["family"]):
        use = d["family"] == family
        if strict:
            # Same noun and the same base prompt are absent from this fit.
            ids = d["prompt_id"]
            noun = np.select(
                [
                    ids < 978,
                    ids < 987,
                    ids < 996,
                    ids < 1005,
                    ids < 1010,
                    ids < 1015,
                    ids < 1020,
                    ids < 1023,
                ],
                [
                    "bread",
                    "apple",
                    "cake",
                    "pizza",
                    "fork",
                    "pencil",
                    "plate",
                    "pencil",
                ],
                default="banana",
            )
            for kind in np.unique(noun[use]):
                yield ~use & (noun != kind), use & (noun == kind)
        else:
            yield ~use, use


def fit(x, y, w):
    # Penalty 0.5, unpenalized intercept; sum of weights equals #images.
    def loss(beta):
        z = x @ beta
        penalty = 0.5 * beta.copy()
        penalty[0] = 0
        obj = w @ (np.logaddexp(0, z) - y * z) + 0.5 * beta @ penalty
        return obj, x.T @ ((expit(z) - y) * w) + penalty

    out = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-10},
    )
    assert out.success, out.message
    return out.x


def forecast(d, regime, observer, extra, strict):
    fixed, var = design(d, regime, observer, extra)
    target = roles(d)["target"]
    # Within-image repeated input states are equivalent for logistic loss.
    # Collapse them exactly; the held-out votes supply training targets only.
    values = []
    xx = []
    weight = []
    owner = []
    lookup = []
    for i, row in enumerate(var):
        unique, rev, cnt = np.unique(
            row, axis=0, return_inverse=True, return_counts=True
        )
        lookup.append(len(owner) + rev)
        values.extend(np.bincount(rev, weights=target[i]) / cnt)
        xx.extend(unique)
        owner.extend([i] * len(cnt))
        weight.extend(cnt / 30)
    x = np.column_stack([fixed[owner], xx])
    y = np.array(values)
    w = np.array(weight)
    pred = np.full(len(x), np.nan)
    for tr, te in groups(d, strict):
        train = tr[owner]
        test = te[owner]
        assert not np.any(te & tr)
        pred[test] = expit(x[test] @ fit(x[train], y[train], w[train]))
    assert np.isfinite(pred).all()
    return pred[lookup]


def first_fact(d, observer, strict):
    x, _ = design(d, "new", observer, False)
    pred = np.zeros(len(x))
    for tr, te in groups(d, strict):
        target = d["a"][tr].mean(1)
        pred[te] = expit(x[te] @ fit(x[tr], target, np.ones(len(target))))
    return pred
