"""Which valid opening slides should we exercise first on a specific new board?"""

import json
import math
from itertools import combinations, permutations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingRegressor

from analysis import boot, interval
from current import top


def fit(X, y, valid, use):
    # Each row in y is an empirical histogram of initial gestures.
    weight = y[use].sum(1)
    assert np.all(weight > 0)
    W = valid[use]
    train = X[use][W]
    loc = train.mean(0)
    scale = np.maximum(train.std(0), 0.15)
    zx = (X - loc) / scale
    n = y[use]
    m = zx[use].reshape(-1, zx.shape[-1])

    def objective(beta):
        scores = (m @ beta).reshape(W.shape)
        scores[~W] = -1e4
        p = softmax(scores, axis=1)
        loss = -np.sum(n * np.log(np.maximum(p, 1e-60))) + 5 * (beta @ beta)
        grad = m.T @ (p * weight[:, None] - n).ravel() + 10 * beta
        return loss, grad

    b = minimize(
        objective,
        np.zeros(m.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=180, ftol=1e-9),
    )
    assert b.success
    z = zx[~use] @ b.x
    z[~valid[~use]] = -1e4
    glm = softmax(z, axis=1)
    tree = HistGradientBoostingRegressor(
        loss="poisson",
        max_leaf_nodes=5,
        max_iter=80,
        l2_regularization=1.0,
        min_samples_leaf=15,
        random_state=76,
    )
    tree.fit(
        train,
        (n / weight[:, None])[W],
        sample_weight=np.broadcast_to(weight[:, None], n.shape)[W] / weight.mean(),
    )
    hgb = np.zeros_like(z)
    hgb[valid[~use]] = tree.predict(X[~use][valid[~use]])
    hgb /= hgb.sum(1, keepdims=True)
    return glm, hgb


def priors(d):
    X = d["X"]
    valid = np.arange(X.shape[1]) < d["n"][:, None] + 10
    glm = np.zeros((4, *valid.shape))
    hgb = np.zeros_like(glm)
    for t in range(4):
        ix = d["retained"] & (d["panel"] != t)
        y = np.zeros_like(valid, int)
        np.add.at(y, (d["board"][ix], d["pick"][ix]), 1)
        for fold in range(3):
            use = d["fold"] != fold
            glm[t, ~use], hgb[t, ~use] = fit(X, y, valid, use)
    ans = dict(base=(glm + hgb) / 2, glm=glm, hgb=hgb)
    old = np.transpose(d["old"], (1, 0, 2))
    old = np.concatenate([old, old.mean(0)[None]])
    for k, m in [("old", old), ("endpoint", d["endpoint"][None])]:
        legal = np.arange(valid.shape[1]) < d["n"][:, None]
        p = ans["base"].copy()
        cond = np.pad(m, ((0, 0), (0, 0), (0, 10)))
        ans[k] = (legal * p).sum(-1, keepdims=True) * cond + (~legal) * p
    for k, v in ans.items():
        ans[k] = 0.99 * v + 0.01 * valid / valid.sum(1, keepdims=True)
        assert np.allclose(ans[k].sum(2), 1)
    return ans


def sample_rows(pool, amount, rng):
    n = len(pool)
    assert n >= amount
    if math.comb(n, amount) <= 256:
        return np.asarray(list(combinations(pool, amount)))
    return pool[rng.random((256, n)).argsort(1)[:, :amount]]


def partitions(code, cgood, sgood):
    car = code // 9
    movable = np.isin(car, car[: len(code) - 10])
    # Labels available after each method's corresponding gate.
    return dict(
        car_grade=cgood.astype(int),
        passed_car=np.where(cgood, car, -3),
        failed_car=np.where(~cgood, car, -3),
        all_car=car,
        swipe_grade=sgood.astype(int),
        passed_swipe=np.where(sgood, code, -3),
        all_swipe=code,
        movable_grade=movable.astype(int),
        movable_car=np.where(movable, car, -3),
    )


def distribution(prior, part, observed):
    # Dirichlet posterior mean with coarsened categorical observations.
    cond = prior[None] * np.equal.outer(part, part)
    cond /= cond.sum(1, keepdims=True)
    post = (8 * prior + cond[observed].sum(1)) / (8 + observed.shape[1])
    return post


def measure(p, n):
    q = p[:, :n]
    q = q / q.sum(1, keepdims=True)
    a = np.stack([top(q, 3).mean(0), -np.log(q).mean(0), top(q, 1).mean(0)], axis=1)
    a = np.pad(a, ((0, 10), (0, 0)))
    return np.column_stack([a, -np.log(p).mean(0)])


def evaluation(d, models, amount, roles):
    itr = np.random.default_rng(937)
    possible = np.arange(len(d["pick"]))
    condition = d["retained"]
    if roles == "external":
        layout = [(condition, d["panel"] == 3, 3)]
    elif roles == "cold_donor":
        layout = [
            (d["cold"] & (d["panel"] != t), condition & (d["panel"] == t), t)
            for t in range(3)
        ]
    elif roles == "cold_target":
        layout = [
            (condition & (d["panel"] != t), d["cold"] & (d["panel"] == t), t)
            for t in range(4)
        ]
    else:
        assert roles == "retained"
        layout = [
            (condition & (d["panel"] == u), condition & (d["panel"] == t), t)
            for u, t in permutations(range(3), 2)
        ]
    results = None
    denom = np.zeros(len(possible))
    passes = np.zeros((len(possible), 4))
    donors = set()
    for supply, independent, t in layout:
        assert not (set(d["worker"][supply]) & set(d["worker"][independent]))
        for j, n in enumerate(d["n"]):
            keep = d["board"] == j
            pool = possible[keep & supply]
            test = possible[keep & independent]
            if len(pool) < amount or len(test) == 0:
                continue
            b = n + 10
            cs = d["choices"][j, :b]
            pc = d["car_good"][j, :b]
            ps = d["slide_good"][j, :b]
            obs = d["pick"][sample_rows(pool, amount, itr)]
            donors.update(pool)
            passes[test] += np.array(
                [
                    val
                    for good in [pc, ps]
                    for val in [good[obs].sum(1).mean(), good[obs].any(1).mean()]
                ]
            )
            prior = models["base"][t, j, :b]
            methods = {k: model[t, j, None, :b] for k, model in models.items()}
            split = partitions(cs, pc, ps)
            for k, part in split.items():
                methods[k] = distribution(prior, part, obs)
            if len(set(cs[pc] // 9)) == 1:
                assert np.allclose(methods["passed_car"], methods["car_grade"])
            # Calibration sensitivity. Compare updating the strongest individual
            # historical predictor with exactly the same information.
            for k in ["glm", "hgb", "old", "endpoint"]:
                for group in ["car_grade", "passed_car", "all_car"]:
                    methods[k + "_" + group] = distribution(
                        methods[k][0], split[group], obs
                    )
            scores = np.stack([measure(p, n) for p in methods.values()], axis=1)
            if results is None:
                results = np.zeros((len(possible), *scores.shape[1:]))
            results[test] += scores[d["pick"][test]]
            denom[test] += 1
    rows = np.flatnonzero(denom > 0)
    passes = passes[rows] / denom[rows, None]
    measures = results[rows] / denom[rows, None, None]
    return list(methods), rows, measures, passes, len(donors)


def compare(d, models, amount, roles):
    methods, ix, result, passes, donors = evaluation(d, models, amount, roles)
    board, pick = d["board"][ix], d["pick"][ix]
    legal = pick < d["n"][board]
    good = d["car_good"][board, pick]
    opts = d["slide_good"][board, pick]
    # All paired comparisons below refer to the same rows, draws, and predictions.
    ww, zz = boot(d)
    ratio1 = np.zeros((len(ww), len(ix)))
    ratio2 = np.zeros_like(ratio1)
    for j in set(board):
        for active, out in [((board == j) & legal, ratio1), (board == j, ratio2)]:
            if active.any():
                people = ww[:, d["worker"][ix][active]]
                out[:, active] = people * (
                    zz[:, j, None] / people.sum(1, keepdims=True)
                )
    ratio1 /= ratio1.sum(1, keepdims=True)
    ratio2 /= ratio2.sum(1, keepdims=True)
    accepted = dict(
        zip(
            [
                "car_expected",
                "car_at_least_one",
                "swipe_expected",
                "swipe_at_least_one",
            ],
            (ratio2[0] @ passes),
        )
    )
    v = dict(
        metrics=[
            "top3_valid",
            "nll_valid",
            "top1_valid",
            "top3_all",
            "nll_all",
            "top3_valid_opt_car_contribution",
            "top3_valid_opt_slide_contribution",
        ],
        attempted=amount,
        accepted=accepted,
        n=len(ix),
        workers=len(set(d["worker"][ix])),
        legal=int(legal.sum()),
        boards=len(set(board)),
        boards_legal=len(set(board[legal])),
        donors=donors,
    )
    select = result[:, :, 0]
    vals = np.stack(
        [
            ratio1 @ select,
            ratio1 @ result[:, :, 1],
            ratio1 @ result[:, :, 2],
            ratio2 @ select,
            ratio2 @ result[:, :, 3],
            ratio1 @ (select * good[:, None]),
            ratio1 @ (select * opts[:, None]),
        ],
        axis=-1,
    )
    m = dict(zip(methods, vals.transpose(1, 0, 2)))
    v["est"] = {k: val[0].tolist() for k, val in m.items()}
    pairs = [
        ("all_car", "base"),
        ("all_swipe", "base"),
        ("car_grade", "base"),
        ("passed_car", "base"),
        ("passed_car", "car_grade"),
        ("failed_car", "car_grade"),
        ("all_car", "passed_car"),
        ("all_swipe", "all_car"),
        ("swipe_grade", "base"),
        ("passed_swipe", "swipe_grade"),
        ("all_car", "endpoint"),
        ("movable_car", "movable_grade"),
    ]
    for k in ["glm", "hgb", "old", "endpoint"]:
        pairs += [(k + "_passed_car", k + "_car_grade"), (k + "_all_car", k)]
    v["differences"] = {
        a + "-vs-" + b: [interval(x) for x in (m[a] - m[b]).T] for a, b in pairs
    }
    return v


def objective(d):
    seq = d["board"]
    pick = d["pick"]
    n = d["n"][seq]
    touch = d["touch"]
    release = d["release"]
    t = {}
    car = d["choices"] // 9
    d["movable"] = np.array([np.isin(c, c[:n]) for c, n in zip(car, d["n"])])
    groups = {
        "all_retained": d["retained"],
        "all_external": d["panel"] == 3,
        "cold_all": d["cold"],
        "cold_retained_workers": d["cold"] & (d["panel"] != 3),
    }
    for name, ix in groups.items():
        g = dict(
            n=int(ix.sum()),
            workers=len(set(d["worker"][ix])),
            boards=len(set(seq[ix])),
            legal=float((pick < n)[ix].mean()),
            noop=float(((pick >= n) & (pick < n + 9))[ix].mean()),
            missing=float((pick == n + 9)[ix].mean()),
            surrender=float(d["surrender"][ix].mean()),
        )
        for desc, target, time in [
            ("car", "car_good", touch),
            ("movable", "movable", touch),
            ("swipe", "slide_good", release),
        ]:
            truth = d[target]
            human = truth[seq, pick][ix]
            solve = truth[seq, d["model"][seq, 0]][ix]
            typ = truth[seq, d["model"][seq, 1]][ix]
            a = dict(
                median_seconds=float(np.nanmedian(time[ix])),
                human=float(human.mean()),
                model_solver=float(solve.mean()),
                model_forecast=float(typ.mean()),
                exact=1.0,
                model_failed_human_passed=int((~solve & human).sum()),
                human_passed_noop=int((human & (pick >= n)[ix]).sum()),
            )
            a["time"] = {
                sec: [
                    int((time[ix] <= sec).sum()),
                    int((human & (time[ix] <= sec)).sum()),
                ]
                for sec in (1, 2, 3, 5)
            }
            g[desc] = a
        t[name] = g
    for desc, target in [("car", "car_good"), ("swipe", "slide_good")]:
        p = d[target][np.arange(len(d["names"]))[:, None], d["model"]]
        t[desc + "_model_boards"] = p.sum(0).tolist()
        ix = d["retained"]
        prob = np.bincount(seq[ix], weights=d[target][seq[ix], pick[ix]]) / np.bincount(
            seq[ix]
        )
        t[desc + "_easy_90"] = dict(
            n=int((prob >= 0.9).sum()),
            model_pass=int(((prob >= 0.9) & p[:, 0]).sum()),
            human_rate_model_missed=prob[~p[:, 0]].tolist(),
        )
    return t


def main():
    d = dict(np.load("starts.npz"))
    models = priors(d)
    report = dict(objective=objective(d))
    for role in ("retained", "cold_donor", "cold_target", "external"):
        for k in (1,) if role == "cold_donor" else (1, 3):
            report[role + str(k)] = compare(d, models, k, role)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
