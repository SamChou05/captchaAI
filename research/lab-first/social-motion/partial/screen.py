"""Replay the private accepted-answer set and success of independent respondents."""

import gzip
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np


def records():
    base = Path("../similarity/panels.jsonl")
    if base.is_file():
        text = base.read_text()
    else:
        text = gzip.decompress(Path(str(base) + ".gz").read_bytes()).decode()
    rows = list(map(json.loads, text.splitlines()))
    for r in rows:
        r["people"] = frozenset(v["person"] for v in r["votes"])
        assert len(r["people"]) == len(r["votes"])
        assert all(v["stimulus"] == r["triple"][v["choice"]] for v in r["votes"])
    return rows


def blocks(rows):
    # Connected groups share a participant across any of their records.
    labels = {p: p for r in rows for p in r["people"]}
    for row in rows:
        sources = {labels[p] for p in row["people"]}
        if len(sources) > 1:
            rep = min(sources)
            labels = {p: rep if c in sources else c for p, c in labels.items()}
    return np.array([labels[next(iter(r["people"]))] for r in rows])


def resample(rows):
    ids, ix = np.unique(blocks(rows), return_inverse=True)
    n = len(ids)
    return np.random.default_rng(93).multinomial(n, np.full(n, 1 / n), size=4000)[:, ix]


def rate(numer, denom, w):
    valid = w @ denom > 0
    if not valid.any():
        return None
    return [
        np.sum(numer) / np.sum(denom),
        *np.quantile((w @ numer)[valid] / (w @ denom)[valid], [0.025, 0.975]),
    ]


def roles(row, k):
    seq = range(len(row["votes"]))
    for indices in combinations(seq, k):
        refs = np.bincount([row["votes"][i]["choice"] for i in indices], minlength=3)
        keep = [row["votes"][i] for i in seq if i not in indices]
        for j, visitor in enumerate(keep):
            others = [x for t, x in enumerate(keep) if t != j]
            # Mean over any remaining evaluator is exact for linear loss statistics.
            target = (
                np.bincount([i["choice"] for i in others], minlength=3) / len(others)
                if others
                else None
            )
            yield refs, visitor, target


def measure(row, k):
    scores = {
        k: int(np.argmax(v)) for k, v in row["probs"].items() if k != "human_caption"
    }
    summary = [Counter() for _ in range(4)]
    e = 0
    for refs, v, _ in roles(row, k):
        keys = refs > 0
        ok = keys[v["choice"]]
        vals = {"mass": 1, "human": int(ok), "chance": keys.mean()}
        for s in (5, 10):
            fast = v["seconds"] <= s
            vals[f"by_{s}s"] = int(fast)
            vals[f"pass_by_{s}s"] = int(fast and ok)
        for side, clip in enumerate(v["presented"]):
            vals[f"position_{side}"] = int(keys[row["triple"].index(clip)])
        for name, i in scores.items():
            vals[name] = int(keys[i])
        for i in [0, keys.sum()]:
            summary[i].update(vals)
        e += 1
    for entry in summary:
        for v in entry:
            entry[v] /= e
    return summary


def experiment(rows, minimum, k):
    rows = [r for r in rows if len(r["people"]) >= minimum]
    table = [measure(r, k) for r in rows]
    w = resample(rows)
    out = {
        "triplets": len(rows),
        "people": len(set.union(*(set(r["people"]) for r in rows))),
        "cohort_sizes": sorted(Counter(blocks(rows)).values()),
        "groups": {},
    }
    for t in range(k + 1):
        vals = {v: np.array([x[t][v] for x in table]) for v in table[0][0]}
        mass = vals.pop("mass")
        z = {"fraction_keys": rate(mass, np.ones(len(mass)), w)}
        z.update({n: rate(v, mass, w) for n, v in vals.items()})
        z["human_minus_ensemble"] = rate(vals["human"] - vals["ensemble"], mass, w)
        z["human_minus_history"] = rate(
            vals["human"] - vals["historical_contrastive"], mass, w
        )
        out["groups"][t] = z
    return out


if __name__ == "__main__":
    items = records()
    print(
        json.dumps(
            {
                str(t) + "_" + str(k): experiment(items, t, k)
                for t, k in [(4, 2), (5, 3), (3, 2)]
            },
            indent=2,
        )
    )
