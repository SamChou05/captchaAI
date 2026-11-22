"""Select repeated English, model-written jokes for blinded pair judgment."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA = "test-clean-annotations-sanitized.csv.gz"


def load(task="a-en"):
    d = pd.read_csv(DATA, keep_default_na=False)
    d = d[d.task == task].copy()
    if task != "a-en":
        d["headline"] = d.prompt
    d["date"] = pd.to_datetime(d.date, format="mixed")
    d = d.sort_values("date", kind="stable")
    d["interval"] = d.groupby("session_id").date.diff().dt.total_seconds()
    d["words"] = d.text.str.split().str.len() + d["text.1"].str.split().str.len()
    d["first"] = ~d.session_id.duplicated()
    return d


def group(d):
    groups = defaultdict(list)
    for row in d.to_dict("records"):
        if row["vote"] not in ("a", "b"):
            continue
        a, b = row["text"], row["text.1"]
        if a == b:
            continue
        order = 1 if a < b else -1
        score = order * (1 if row["vote"] == "a" else -1)
        systems = (row["system_id_a"], row["system_id_b"])[::order]
        context = row["headline"] or row["word1"] + " / " + row["word2"]
        key = (row["prompt_id"], context, *sorted([a, b]))
        if any(r["rater"] == row["session_id"] for r in groups[key]):
            continue
        groups[key].append(
            {"rater": row["session_id"], "label": score, "systems": systems}
        )
    return groups


def sample(groups):
    rng = np.random.default_rng(7491)
    keys = sorted(k for k in groups if len(groups[k]) >= 2)
    rng.shuffle(keys)
    return [(k, int(rng.choice([-1, 1]))) for k in keys]


def packet(d):
    groups = group(d)
    out = []
    for k, sign in sample(groups):
        aa, bb = k[2:][::sign]
        out.append([k[1], aa, bb])
    Path("sem_blind.json").write_text(json.dumps(out))
    print(len(out))


def audit(d):
    d = d.copy()
    counts = {}
    for k, rows in [("all", d), ("first", d[d["first"]]), ("short", d[d.words <= 40])]:
        interval = rows.interval.dropna()
        counts[k] = {
            "n": len(rows),
            "sessions": rows.session_id.nunique(),
            "median_words": float(rows.words.median()),
            "skip": float((rows.vote == "n").mean()),
            "tie": float((rows.vote == "t").mean()),
            "median_intervote_seconds": None
            if len(interval) == 0
            else float(interval.median()),
        }
    return counts


def pack(task, offset=0):
    d = load(task)
    summary = audit(d)
    grouped = group(d)
    picks = sample(grouped)
    codex = json.loads(Path("readers.json").read_text())[
        "text" if task == "a-en" else "gif"
    ]
    if task != "a-en":
        codex = codex[offset : offset + len(picks)]
    assert len(codex) == len(picks)
    systems = sorted(set(d.system_id_a) | set(d.system_id_b))

    def design(ss):
        result = np.zeros(len(systems))
        result[systems.index(ss[0])] += 1
        result[systems.index(ss[1])] -= 1
        return result

    allrows = [
        (k[0], row["rater"], design(row["systems"]), row["label"])
        for k, v in grouped.items()
        for row in v
    ]
    prompt, rater, x, y = map(np.array, zip(*allrows))
    rows = []
    for i, ((k, sign), choice) in enumerate(zip(picks, codex)):
        refs = grouped[k]
        held = {r["rater"] for r in refs}
        allow = ~np.isin(prompt, [key[0] for key, _ in picks]) & ~np.isin(
            rater, list(held)
        )
        estimator = LogisticRegression(C=1, fit_intercept=False).fit(x[allow], y[allow])
        score = estimator.decision_function(
            np.array([design(r["systems"]) for r in refs])
        ).mean()
        reader = sign * (1 if choice == "A" else -1)
        rows.append(
            {
                "index": i,
                "prompt": str(k[0]),
                "labels": [v["label"] for v in refs],
                "raters": [int(np.where(rater == v["rater"])[0][0]) for v in refs],
                "prior": score,
                "codex": reader,
                "length": [len(s.split()) for s in k[2:]],
            }
        )
    return {"audit": summary, "items": rows}


def estimates(rows):
    # First chronological vote predicts a later voter. Fit supplementary fusion
    # using other prompts and rater-disjoint observations.
    labels = np.array([r["labels"][:2] for r in rows])
    priors = np.array([r["prior"] for r in rows])
    codex = np.array([r["codex"] for r in rows])
    length = np.array([r["length"] for r in rows])
    prompt = np.array([r["prompt"] for r in rows])
    guesses = {
        "human": labels[:, 0],
        "codex": codex,
        "prior": np.sign(priors),
        "shorter": np.sign(length[:, 1] - length[:, 0]),
    }
    fit = np.column_stack([priors, codex])
    for name, x in [
        ("combined", fit),
        ("plus_vote", np.column_stack([fit, labels[:, 0]])),
    ]:
        result = []
        for i, r in enumerate(rows):
            raters = set(r["raters"])
            mask = np.array(
                [
                    a["prompt"] != r["prompt"] and not raters.intersection(a["raters"])
                    for a in rows
                ]
            )
            v = labels[mask, 1]
            if len(set(v)) < 2:
                result.append(codex[i])
                continue
            model = LogisticRegression(C=1, fit_intercept=False).fit(x[mask], v)
            result.append(model.predict(x[i : i + 1])[0])
        guesses[name] = np.array(result)
    result = {}
    for mode, m in [
        ("all", np.ones(len(rows), bool)),
        ("short", length.sum(axis=1) <= 40),
    ]:
        _, group = np.unique(prompt[m], return_inverse=True)
        n = 1 + group.max()
        loads = np.random.default_rng(81355).multinomial(
            n, np.full(n, 1 / n), size=5000
        )
        denom = loads @ np.bincount(group)
        tab = {}
        base = codex[m] * labels[m, 1]
        for k, pred in guesses.items():
            hit = (pred[m] * labels[m, 1] + 1) / 2
            if k == "human":
                sym = hit.mean()
            elif k in ("combined", "plus_vote"):
                sym = None
            else:
                sym = ((pred[m, None] * labels[m] + 1) / 2).mean()
            delta = hit - (base + 1) / 2
            samples = loads @ np.bincount(group, weights=delta) / denom
            tab[k] = {
                "accuracy": hit.mean(),
                "symmetric": sym,
                "delta_vs_codex": delta.mean(),
                "delta_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
        result[mode] = {
            "pairs": int(m.sum()),
            "prompts": int(n),
            "sessions": len(
                {s for k, r in enumerate(rows) if m[k] for s in r["raters"]}
            ),
            "results": tab,
        }
    return result


if __name__ == "__main__":
    packet(load())
