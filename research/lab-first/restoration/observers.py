"""Compare a marginal human preference and a blinded Codex choice on fixed shortlists."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import evaluate, fit, interval, scores
from inputs import HERE, ROOT, A, B, load


def freeze():
    with (ROOT / "reader_key.csv").open() as f:
        key = list(csv.DictReader(f))
    guesses = {}
    for i in (1, 2, 3):
        folder = ROOT / "blind" / f"r{i}"
        with (folder / "answers.csv").open() as f:
            rows = list(csv.reader(f))
        assert [r[0] for r in rows] == (folder / "queue.txt").read_text().splitlines()
        for p, ans in rows:
            assert ans in ("A", "B", "T")
            guesses[str(i), p] = ans
    assert len(key) == len(guesses) == 200
    with (HERE / "codex.csv").open("w") as f:
        w = csv.DictWriter(f, [*key[0], "answer"], lineterminator="\n")
        w.writeheader()
        for r in sorted(key, key=lambda i: int(i["group"])):
            w.writerow(dict(r, answer=guesses[r["reader"], r["panel"]]))


def predictions(data):
    best = data["best"].argmax(1)
    raw = []
    with (HERE / "codex.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200
    for i, r in enumerate(rows):
        assert int(r["group"]) == i + 1
        expected = ["ABCD"[A[best[i]]], "ABCD"[B[best[i]]]]
        assert sorted([r["middle"], r["right"]]) == expected
        answer = r["answer"]
        if answer == "T":
            raw.append(0)
        else:
            selected = {"A": r["middle"], "B": r["right"]}[answer]
            raw.append(1 if selected == expected[0] else -1)
    return np.array(raw)


def models(d, personal, advice):
    def repeat_rows(x):
        return np.broadcast_to(x[:, None], (200, 3, x.shape[-1]))

    human = personal[:, :, None]
    codex = repeat_rows(advice[:, None])
    f = d["feat"][d["best"]]
    features = {"human": human, "codex": codex}
    for name, base in [
        ("specialist", f[:, :1]),
        ("fusion", f),
        ("reference", d["priv"][d["best"]]),
    ]:
        v = repeat_rows(base)
        features[name] = v
        features[name + "_human"] = np.concatenate([v, human], axis=-1)
        features[name + "_codex"] = np.concatenate([v, codex], axis=-1)
        features[name + "_both"] = np.concatenate([v, codex, human], axis=-1)
    return features


def report(scored, mask, comparisons):
    ret = {k: v[mask].mean(0).tolist() for k, v in scored.items()}
    change = {
        a + " to " + b: interval((scored[b][mask] - scored[a][mask]) * [100, -1])
        for a, b in comparisons
    }
    return {"n": int(mask.sum()), "metrics": ret, "changes": change}


def transfer(d, codex, human):
    x = d["feat"][d["best"]]
    y = 0.5 + 0.5 * human.mean(1)
    rng = np.random.default_rng(6155)
    estimated = {s: np.zeros((200, 2)) for s in ["human64", "codex64", "specialist64"]}
    for f in range(5):
        test = d["fold"] == f
        for _ in range(100):
            g = rng.choice(np.flatnonzero(~test), 64, replace=False)
            h = human[g, rng.integers(3, size=len(g))]
            for model, labels in zip(estimated, (h, codex[g], np.sign(x[g, 0]))):
                w = fit(x[g], 0.5 + 0.5 * labels, len(g))
                estimated[model][test] += scores(expit(x[test] @ w), y[test]) / 100
    return report(
        estimated,
        np.ones(200, bool),
        [("codex64", "human64"), ("specialist64", "human64")],
    )


def decision_effects(scored, ids, gap, pristine, primary):
    # Reapply the fixed quota to each bootstrap sample.
    low = ids[np.argsort(gap[ids], kind="stable")[:50]]
    subsets = {"all": ids, "without_gt": ids[~pristine[ids]], "low_margin": low}
    effects = {}
    for subset, groups in subsets.items():
        for a, b in primary:
            effects[f"{subset}/{a} to {b}"] = (
                scored[b][groups] - scored[a][groups]
            ).mean(0)

    # Start with a fixed automatic model on all items, then query the indicated
    # reviewer on the low-margin quarter. Compare full-batch means.
    for base in ["fusion", "specialist"]:
        before = scored[base]
        current = before[ids].mean(0)
        auto = scored[base + "_codex"]
        codex50 = current + (auto[low] - before[low]).sum(0) / len(ids)
        human50 = current + (scored[base + "_human"][low] - before[low]).sum(0) / len(
            ids
        )
        gain50 = (scored[base + "_both"][low] - auto[low]).sum(0) / len(ids)
        effects[f"{base}/base to human50"] = human50 - current
        effects[f"{base}/base to codex50"] = codex50 - current
        effects[f"{base}/codex50 to human50"] = human50 - codex50
        effects[f"{base}/codex200 to human50"] = human50 - auto[ids].mean(0)
        effects[f"{base}/codex200 to codex200 + human50"] = gain50
    return {k: v * [100, -1] for k, v in effects.items()}


def refit(feats, fold, target, primary, gap, pristine, reps):
    rng = np.random.default_rng(31540)
    keys = {"fusion", "specialist"} | {k for pair in primary for k in pair}
    trials = []
    for rep in range(reps + 1):
        ids = rng.integers(200, size=200) if rep else np.arange(200)
        count = np.bincount(ids, minlength=200)
        res = {k: evaluate(fold, feats[k], target, count) for k in keys}
        trials.append(decision_effects(res, ids, gap, pristine, primary))
    out = {}
    for k, point in trials[0].items():
        values = [s[k] for s in trials[1:]]
        ends = np.quantile(values, [0.025, 0.975], axis=0)
        out[k] = np.vstack([point, ends]).T.tolist()
    return out


def run(reps):
    d = load()
    codex = predictions(d)
    votes = d["votes"][d["best"]]
    outcomes = 0.5 + 0.25 * (votes.sum(1, keepdims=True) - votes)
    fs = models(d, votes, codex)
    fold = d["fold"]
    scored = {k: evaluate(fold, x, outcomes) for k, x in fs.items()}
    gap = abs(d["feat"][d["best"], 0])
    low = np.zeros(200, bool)
    low[np.argsort(gap, kind="stable")[:50]] = True
    priors = [
        ("fusion_codex", "fusion_human"),
        ("fusion_codex", "fusion_both"),
        ("specialist_codex", "specialist_human"),
        ("specialist_codex", "specialist_both"),
    ]
    more = [
        ("specialist", "specialist_codex"),
        ("specialist", "specialist_human"),
        ("fusion", "fusion_codex"),
        ("fusion", "fusion_human"),
        ("reference_codex", "reference_both"),
        ("codex", "human"),
    ]
    disagree = codex * np.sign(d["feat"][d["best"], 0]) < 0
    subsets = [
        ("all", np.ones(200, bool)),
        ("without_gt", ~d["pristine"]),
        ("low_margin", low),
        ("low_no_gt", low & ~d["pristine"]),
        ("auto_disagree", disagree),
    ]
    data = {k: report(scored, v, priors + more) for k, v in subsets if v.any()}
    data["transfer"] = transfer(d, codex, votes)
    data["method"] = {
        "score_order": ["agreement", "brier"],
        "changes": ["agreement_gain_pp", "brier_reduction"],
        "model_ties": int((codex == 0).sum()),
        "human_ties": int((votes == 0).sum()),
        "specialist_ties": int((gap == 0).sum()),
        "refit_draws": reps,
    }
    if reps:
        data["refit_intervals"] = refit(
            fs, fold, outcomes, priors, gap, d["pristine"], reps
        )
    (ROOT / "observers.json").write_text(json.dumps(data, indent=2) + "\n")
    for k, _ in subsets:
        if k in data:
            print(
                k,
                data[k]["n"],
                {s: round(v[0], 4) for s, v in data[k]["metrics"].items()},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--reps", type=int, default=1000)
    opts = p.parse_args()
    if opts.freeze:
        freeze()
    run(opts.reps)
