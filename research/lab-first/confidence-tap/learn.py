"""Transfer a passing person's confidence to a class estimator and a confidence forecaster."""

from collections import defaultdict

import numpy as np
from base import load, train_head
from fetch import LEVELS
from scipy.special import softmax
from study import interval, ridge, subsets, weights, write

DRAWS = 20
BUDGET = 128


def group(d, panel, challenge):
    case = d["idx"]
    mask = (d["split"][case] == 1) & (d["panel"] == panel)
    if challenge:
        mask &= d["hard"][case]
    candidates = defaultdict(list)
    for k in np.flatnonzero(mask):
        candidates[d["photo"][case[k]]].append(k)
    return list(candidates.values())


def aggregate(choice, weight):
    concentration = weight[:, None]
    class_key = np.eye(16)[choice]
    return class_key * concentration + (1 - class_key) * (1 - concentration) / 15


def grades(d, j, rng, old, confidence):
    actual = d["votes"][j, 3]
    order = actual.copy()
    shuffled = actual.copy()
    historic = actual.copy()
    grade = actual.copy()
    case = d["idx"][j]
    for n in LEVELS:
        ix = np.flatnonzero(d["noise"][case] == n)
        pos = np.argsort(d["prob_true"][case[ix]])
        order[ix[pos]] = np.sort(actual[ix])
        loc = case[ix]
        historic[ix[np.argsort(old[loc, d["truth"][loc]])]] = np.sort(actual[ix])
        grade[ix[np.argsort(confidence[loc])]] = np.sort(actual[ix])
        shuffled[ix] = rng.permutation(actual[ix])
    return {
        "human": actual,
        "ranked": order,
        "shuffle": shuffled,
        "history_ranked": historic,
        "history_grade": grade,
    }


def student(d, acq, chosen, labels, reliability, binary, history):
    case = d["idx"][acq]
    y = d["truth"][case]
    w = reliability[labels["human"]]
    target = {name: aggregate(y, reliability[v]) for name, v in labels.items()}
    target["mean"] = aggregate(y, np.full(len(case), w.mean()))
    target["binary_grade"] = aggregate(y, binary[(labels["human"] == 2).astype(int)])
    target["hard"] = np.eye(16)[y]
    target["distill"] = d["teacher"][case]
    target["history_distill"] = history[case]
    target["posterior"] = aggregate(y, d["prob_true"][case].clip(0.07))
    x = d["soft_features"]
    attempts = d["idx"][chosen]
    b = {"hard_all_attempts": train_head(x[attempts], np.eye(16)[d["truth"][attempts]])}
    b["all_human_choices"] = train_head(x[attempts], np.eye(16)[d["votes"][chosen, 2]])
    for name, v in target.items():
        b[name] = train_head(x[case], v)
    return b


def grade_predictions(d, source, acq, labels, tst, historical):
    # Estimate P(high | correct) on novel items and people.
    X = d["features"]
    a = d["idx"][acq]
    n = d["noise"]
    s = d["idx"][source]
    yref = d["high"][source].astype(float)
    y = {k: (v == 2).astype(float) for k, v in labels.items()}
    y["historical_pseudo"] = historical[a]
    model = ridge(X[a], np.column_stack(list(y.values())), X[tst])
    preds = dict(zip(y, model.T))
    preds["history"] = historical[tst]
    preds["global"] = np.repeat(y["human"].mean(), len(tst))

    def avg(level):
        z = y["human"][n[a] == level]
        return (z.sum() + 2 * y["human"].mean()) / (len(z) + 2)

    by = {k: avg(k) for k in LEVELS}
    preds["level"] = np.array([by[k] for k in n[tst]])
    preds["category_and_level"] = ridge(X[a, :20], y["human"], X[tst, :20])
    low = np.column_stack([d["prob_true"], np.eye(4)[np.searchsorted(LEVELS, n)]])
    preds["simple"] = ridge(low[a], y["human"], low[tst])
    preds["posterior"] = d["prob_true"][tst]
    for k in ["human", "ranked", "historical_pseudo"]:
        preds["history_plus_" + k] = ridge(X[np.r_[s, a]], np.r_[yref, y[k]], X[tst])
    return preds


def classify(pred, y):
    p = pred[np.arange(len(y)), y]
    return {
        "accuracy": (pred.argmax(1) == y).astype(float),
        "confidence_gap": pred.max(1) - (pred.argmax(1) == y),
        "nll": -np.log(p.clip(1e-12)),
        "brier": (pred**2).sum(1) - 2 * p + 1,
    }


def draw(d, challenge):
    rng = np.random.default_rng(72849)
    idx = d["idx"]
    sal = d["panel"]
    mask = d["split"][idx] == 2
    outcomes = np.flatnonzero(mask)
    test_case = idx[outcomes]
    result = defaultdict(
        lambda: defaultdict(lambda: np.full((DRAWS, len(outcomes)), np.nan))
    )
    count = []
    for panel in range(3):
        donor = (panel + 1) % 3
        target = (panel + 2) % 3
        t = np.flatnonzero(sal[outcomes] == target)
        z = outcomes[t]
        cases = test_case[t]
        uniq, rev = np.unique(cases, return_inverse=True)
        src = np.flatnonzero((sal == panel) & (d["split"][idx] == 0))
        old = src[d["passed"][src]]
        reliability = np.array(
            [d["passed"][src][d["votes"][src, 3] == k].mean() for k in range(3)]
        )
        binary = np.array(
            [d["passed"][src][d["high"][src] == k].mean() for k in range(2)]
        )
        assert np.all(reliability > 1 / 16)
        historical = ridge(
            d["features"][idx[old]], d["high"][old].astype(float), d["features"]
        )
        history_choice = train_head(
            d["soft_features"][idx[src]], np.eye(16)[d["votes"][src, 2]]
        )
        history_prob = softmax(d["soft_features"] @ history_choice, axis=1)
        pool = group(d, donor, challenge)
        passes = []
        for j in range(DRAWS):
            size = min(len(pool), BUDGET)
            chosen = np.array(
                [
                    rng.choice(pool[pos])
                    for pos in rng.choice(len(pool), size, replace=False)
                ]
            )
            assert len(set(d["photo"][idx[chosen]])) == len(chosen)
            acq = chosen[d["passed"][chosen]]
            marks = grades(d, acq, rng, history_prob, historical)
            passes.append(len(acq))
            fitted = student(d, acq, chosen, marks, reliability, binary, history_prob)
            models = {
                k: softmax(d["soft_features"][uniq] @ b, axis=-1)[rev]
                for k, b in fitted.items()
            }
            models["reference"] = d["teacher"][cases]
            models["free"] = d["free"][cases]
            models["history"] = history_prob[cases]
            for k, p in models.items():
                for label, y in [
                    ("truth", d["truth"][cases]),
                    ("people", d["votes"][z, 2]),
                ]:
                    for metric, v in classify(p, y).items():
                        result[label + "_" + metric][k][j, t] = v
            confidence = grade_predictions(d, old, acq, marks, uniq, historical)
            for k, v in confidence.items():
                result["high_brier"][k][j, t] = (v[rev] - d["high"][z]) ** 2
        count.append(
            {
                "history_panel": panel,
                "reference_votes": len(src),
                "source_photos": len(pool),
                "attempts": size,
                "pass_average": float(np.mean(passes)),
                "pass_range": [min(passes), max(passes)],
                "grade_reliability": reliability.tolist(),
            }
        )
    return outcomes, result, count


def summarize(d, challenge):
    people, values, count = draw(d, challenge)
    end = {"cost": count}
    idx = d["idx"][people]
    masks = subsets(d, idx)
    if challenge:
        masks = {"dense_miss": masks["dense_miss"]}
    for subset, s in masks.items():
        metrics = {}
        use = d["passed"][people]
        w = weights(d["photo"][idx[s]], d["person"][people[s]])
        conditional = weights(d["photo"][idx[s & use]], d["person"][people[s & use]])
        for measure, records in values.items():
            lo = measure == "high_brier"
            mask = s & use if lo else s
            v = {k: x[:, mask] for k, x in records.items()}
            ref = ["human", "history_plus_human"] if lo else ["human"]
            effect = {}
            spread = {}
            for target in ref:
                for k, x in v.items():
                    if k == target:
                        continue
                    if target == "history_plus_human" and not k.startswith("history"):
                        continue
                    name = target + "_minus_" + k
                    delta = v[target] - x
                    effect[name] = interval(delta.mean(0), conditional if lo else w)
                    spread[name] = round(float(delta.mean(1).std(ddof=1)), 6)
            metrics[measure] = {
                "n": int(mask.sum()),
                "scores": {k: round(float(x.mean()), 6) for k, x in v.items()},
                "differences": effect,
                "acquisition_sd": spread,
            }
        end[subset] = metrics
    return end


def main():
    d = load()
    write(
        "transfer.json", {"all": summarize(d, False), "challenge": summarize(d, True)}
    )


if __name__ == "__main__":
    main()
