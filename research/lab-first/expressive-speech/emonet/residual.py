"""How much does a visitor's exact grade add after a broad presence check?

Experts are assigned to roles using all possible orders. The outcome judge is
excluded from every training example, even when they occupy an input role.
Training holds out the tested clip stem. Results cover *observed* triples.
"""

import itertools, json
import numpy as np
from scipy.linalg import solve
from evaluate import partition
from bounds import predict, guesses, ratio, cases


def combinations(x, nrole, mode):
    ix = []
    grade = []
    author = []
    ok = []
    prob = []
    for k, row in enumerate(x):
        choices = list(itertools.permutations(np.flatnonzero(row >= 0), nrole))
        for t in choices:
            v = row[list(t)]
            ix.append(k)
            grade.append(v)
            author.append(t)
            ok.append(mode == "review" or (v[0] > 0 and v[1] > 0))
            prob.append(1 / len(choices))
    grade = np.array(grade)
    return dict(
        ix=np.array(ix),
        v=grade,
        rater=np.array(author),
        valid=np.array(ok),
        mass=np.array(prob),
    )


def makefeatures(ids, grade, styles, score, length, mode, extra):
    result = [np.ones(len(ids)), score[ids], np.log(length[ids]), styles[ids]]
    if mode == "pass":
        result.append(grade[:, 0] - 1.0)
    if extra:
        a = grade[:, -2]
        if mode == "review":
            result.append((a > 0).astype(float))
        result.append((a == 2).astype(float))
    return np.column_stack(result)


def fit_seq(d, records, mode, extra):
    n = len(d["human"])
    ix = records["ix"]
    values = records["v"]
    ids = records["rater"]
    wt = records["mass"]
    valid = records["valid"]
    Y = np.column_stack([values[:, -1] / 2, (values[:, -1] == 2).astype(float)])
    all_labels = np.r_[d["label"], d["long_label"]]
    styles = (all_labels[:, None] == np.unique(all_labels)).astype(float)
    raw = np.r_[d["specialist"], d["long_specialist"]]
    sec = np.r_[d["duration"], d["long_duration"]]
    X = makefeatures(ix, values, styles, raw, sec, mode, extra)
    short = ix < n
    sub_ix = ix[short]
    Z = np.column_stack([X[short], d["gemma"][sub_ix], d["qwen"][sub_ix]])
    score = np.zeros((len(sub_ix), 2))
    fold = partition(d)
    covered = []
    for j in range(6):
        test = ids[short, -1] == j
        if not test.any():
            continue
        allowed = valid & (ids != j).all(1)
        tr = (~short) & allowed

        def ridge(features, residual, mask, weights):
            x = features[mask]
            w = weights[mask, None]
            # A small ridge prior is useful for sparse expert/label combinations.
            return solve(
                x.T @ (w * x) + np.eye(x.shape[1]),
                x.T @ (w * residual[mask]),
                assume_a="pos",
            )

        priors = X[short] @ ridge(X, Y, tr, wt)
        for f in np.unique(fold):
            tr2 = allowed[short] & (fold[sub_ix] != f)
            te2 = test & (fold[sub_ix] == f)
            if not te2.any():
                continue
            covered.append(
                [int(np.unique(ix[tr]).size), int(np.unique(sub_ix[tr2]).size)]
            )
            residual = ridge(Z, Y[short] - priors, tr2, wt[short])
            score[te2] = np.clip(priors[te2] + Z[te2] @ residual, 0, 1)
    return score, Y[short], np.amin(covered, 0).tolist()


def statistical(d, idx, target, wt, loss):
    # Crossed uncertainty over named styles and evaluation experts, conditional on fits.
    labels = np.unique(d["label"])
    groups = np.searchsorted(labels, d["label"][idx])
    pair = groups * 6 + target
    num = np.bincount(pair, weights=wt * loss, minlength=len(labels) * 6)
    den = np.bincount(pair, weights=wt, minlength=len(labels) * 6)
    rng = np.random.default_rng(92)
    s = rng.exponential(size=(2000, len(labels)))
    u = rng.exponential(size=(2000, 6))
    joint = (s[:, :, None] * u[:, None, :]).reshape(2000, -1)
    bs = (joint @ num) / (joint @ den)
    return [num.sum() / den.sum(), *np.quantile(bs, [0.025, 0.975])]


def subset(d, records, base, more, truth, mode):
    short = records["ix"] < len(d["case"])
    data = {k: v[short] for k, v in records.items()}
    ix = data["ix"]
    valid = data["valid"]
    ws = data["mass"]
    grade = data["v"]
    expert = data["rater"][:, -1]
    p = guesses(predict(d), "presence")
    itemd = {}
    masks = {"all": np.ones(len(ix), bool), "up_to_2s": d["duration"][ix] <= 2}
    if mode == "pass":
        masks["model_miss"] = p["learned"][ix] == 0
    for key, mask in masks.items():
        wt = valid * mask * ws
        point = {
            "eligible_mass": wt.sum() / ws.sum(),
            "items_ever_eligible": np.unique(ix[wt > 0]).size,
            "mass_if_uniform_order": wt.sum(),
        }
        if mode == "pass":
            point["different_grade"] = float(
                (wt * (grade[:, 0] != grade[:, 1])).sum() / wt.sum()
            )
            point["mild_rate"] = float((wt * (grade[:, 1] == 1)).sum() / wt.sum())
            point["outcome_presence"] = float(
                (wt * (grade[:, 2] != 0)).sum() / wt.sum()
            )
        for j, name in enumerate(["grade_mse", "strong_brier"]):
            a = (base[:, j] - truth[:, j]) ** 2
            b = (more[:, j] - truth[:, j]) ** 2
            gain = a - b
            opts = []
            for i in np.unique(ix[mask]):
                who = ix == i
                keep = valid[who]
                opts.append(np.stack([gain[who] * keep, keep.astype(float)], axis=1))
            point[name] = dict(
                control=np.sum(a * wt) / wt.sum(),
                plus_vote=np.sum(b * wt) / wt.sum(),
                difference=statistical(d, ix, expert, wt, gain),
                unknown_order_bounds=ratio(opts),
            )
        itemd[key] = point
    return itemd


def run(mode):
    d = cases(3)
    nrole = 2 if mode == "review" else 3
    full = np.r_[d["human"], d["long_human"]]
    rec = combinations(full, nrole, mode)
    pre, y, count = fit_seq(d, rec, mode, False)
    more, _, _ = fit_seq(d, rec, mode, True)
    result = subset(d, rec, pre, more, y, mode)
    result["min_train_long_short"] = count
    return result


if __name__ == "__main__":
    print(
        json.dumps({m: run(m) for m in ["review", "pass"]}, indent=2, allow_nan=False)
    )
