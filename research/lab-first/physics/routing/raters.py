"""Compare paired scores from one person with crossed scores on exactly the same clips."""

import gzip
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replication"))
from cohorts import EXCLUDE, load

NAMES = {
    "ltxa": "ltx-2-19b-dev",
    "ltxb": "ltx-2.3-22b-dev",
    "cosmosa": "cosmos-predict2.5-2b",
    "cosmosb": "cosmos-predict2.5-14b",
    "veo": "veo-3.1",
    "wan": "wan2.2-i2v-a14b",
}
COLUMNS = ["agreement", "quality_above_random", "ties", "axis_margin_mae"]


def corpus():
    items = defaultdict(dict)
    with gzip.open(ROOT / "grounded" / "broad.json.gz", "rt") as file:
        for r in json.load(file):
            p = int(r["prompt_id"])
            if p in EXCLUDE:
                continue
            items[p][r["model"]] = {
                str(k): np.array(v, dtype=float) for k, v in r["votes"].items()
            }
    return items


def prior(data):
    result = {}
    for p, clips in data.items():
        banned = set().union(*(v.keys() for v in clips.values()))
        scores = defaultdict(list)
        for prompt, others in data.items():
            if prompt == p:
                continue
            for key, vs in others.items():
                vals = [v for k, v in vs.items() if k not in banned]
                if vals:
                    scores[key].append(np.mean(vals))
        result[p] = {m: np.mean(v) for m, v in scores.items()}
    return result


def all_values(delta):
    return np.r_[delta, np.mean(delta)]


def measure(delta, y, reference):
    direction = np.sign(np.round(delta, 10))
    truth = np.sign(round(y, 10))
    return np.array(
        [
            0.5 + 0.5 * direction * truth,
            0.5 * direction * y,
            1 - abs(direction),
            abs(delta - reference),
        ]
    )


def compared(a, b, minimum, prior_score, model_score):
    people = sorted(set(a) & set(b))
    out = defaultdict(list)
    if min(len(a), len(b)) < 2 + minimum or len(people) < 2:
        return None
    for i, j in combinations(people, 2):
        left = np.mean([v for u, v in a.items() if u not in (i, j)], axis=0)
        right = np.mean([v for u, v in b.items() if u not in (i, j)], axis=0)
        ref = all_values(left - right)
        methods = {
            "same": [all_values(a[i] - b[i]), all_values(a[j] - b[j])],
            "different": [all_values(a[i] - b[j]), all_values(a[j] - b[i])],
        }
        # The marginal rating distribution is identical between arms.
        assert np.allclose(
            np.mean(methods["same"], 0), np.mean(methods["different"], 0)
        )
        for name, choices in methods.items():
            for k, criterion in enumerate(["order", "persistence", "prompt", "full"]):
                out[name + "_" + criterion].append(
                    np.mean([measure(v[k], ref[3], ref[k]) for v in choices], axis=0)
                )
        out["prior"].append(measure(prior_score, ref[3], ref[3]))
        if model_score is not None:
            out["codex"].append(measure(model_score, ref[3], ref[3]))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def compute(data, scores, minimum):
    mapped = {}
    for name in ("discovery", None):
        for row in load(name, machines=[]):
            mapped[(int(row["prompt_id"]), NAMES[row["gen"]])] = row["answers"].mean()
    results = []
    for p, d in data.items():
        for a, b in combinations(sorted(d), 2):
            model = None
            if (p, a) in mapped and (p, b) in mapped:
                model = mapped[p, a] - mapped[p, b]
            result = compared(d[a], d[b], minimum, scores[p][a] - scores[p][b], model)
            if result:
                family = "other"
                for key, i, j in [
                    ("discovery", "veo", "wan"),
                    ("ltx", "ltxa", "ltxb"),
                    ("cosmos", "cosmosa", "cosmosb"),
                ]:
                    if {a, b} == {NAMES[i], NAMES[j]}:
                        family = key
                results.append((p, family, result))
    return results


def report(rows):
    if not rows:
        return {"n": 0}
    prompts, ix = np.unique([r[0] for r in rows], return_inverse=True)
    n = len(prompts)
    w = (
        np.random.default_rng(65013)
        .multinomial(n, np.full(n, 1 / n), size=5000)[:, ix]
        .astype(float)
    )
    w /= w.sum(1, keepdims=True)
    common = set.intersection(*(set(r[2]) for r in rows))
    arms = {k: np.array([r[2][k] for r in rows]) for k in sorted(common)}
    out = {"n": len(rows), "prompts": n, "arms": {}, "same_minus_different": {}}
    for key, x in arms.items():
        out["arms"][key] = dict(zip(COLUMNS, x.mean(0), strict=True))
        if key.startswith("same_"):
            diff = x - arms[key.replace("same_", "different_")]
            ci = np.quantile(w @ diff, [0.025, 0.975], axis=0)
            val = np.vstack((diff.mean(0), ci)).T
            out["same_minus_different"][key] = dict(
                zip(COLUMNS, val.tolist(), strict=True)
            )
    return out


if __name__ == "__main__":
    data = corpus()
    scores = prior(data)
    out = {}
    for minimum in (1, 2):
        rows = compute(data, scores, minimum)
        res = {"all": report(rows)}
        for name in ("discovery", "ltx", "cosmos"):
            res[name] = report([r for r in rows if r[1] == name])
        res["codex_subsample"] = report([r for r in rows if "codex" in r[2]])
        out[minimum] = res
    print(json.dumps(out, indent=2))
