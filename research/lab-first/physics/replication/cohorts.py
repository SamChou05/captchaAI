"""Load PhyGround discovery or independent-output cohorts with identical fields."""

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
AXES = ["PTV", "persistence", "SA"]
EXCLUDE = {52, 66}


def read(path):
    return json.loads(path.read_text())


def people(folder):
    rows = read(folder / "manifest.json")
    for r in rows:
        r.setdefault("family", "discovery")
        r["votes"] = {pid: np.array(v, float) for pid, v in r["votes"].items()}
    return rows


def load(
    family=None, include_excluded=False, partial=False, *, machines=("phyjudge", "qwen")
):
    """Return interleaved rows holding original scores, named raters and each model's three ratings.

    family: None (pooled), 'ltx', 'cosmos', or 'discovery'. For partial runs retain only
    complete scored pairs. Both reader files must be final, regardless of machine coverage.
    """
    folder = ROOT.parent / "grounded" if family == "discovery" else ROOT
    rows = people(folder)
    order = read(folder / "order.json")
    draws = {}
    for name in ["answers", "replicate"]:
        scores = (folder / "reader" / f"{name}.txt").read_text().splitlines()
        assert len(scores) == len(order) and all(
            len(v) == 6 and set(v) <= set("12345") for v in scores
        )
        draws[name] = {
            k: s
            for ids, line in zip(order, scores)
            for k, s in zip(ids, np.array(list(map(float, line))).reshape(2, 3))
        }
    scores = {}
    for name in machines:
        path = folder / f"{name}.jsonl"
        items = [json.loads(v) for v in path.read_text().splitlines()]
        values = {
            p["id"]: np.array([p["scores"][x]["probs"] for x in AXES]) for p in items
        }
        assert len(values) == len(items)
        scores[name] = values
    kept = []
    for r1, r2 in zip(rows[::2], rows[1::2]):
        if family is not None and r1["family"] != family:
            continue
        if not include_excluded and r1["prompt_id"] in EXCLUDE:
            continue
        missing = any(r["id"] not in scores[k] for r in (r1, r2) for k in machines)
        if partial and missing:
            continue
        for row in (r1, r2):
            key = row["id"]
            for k, data in draws.items():
                row[k] = data[key]
            cs = np.stack([row[k] for k in draws])
            row["codex"] = cs.mean(axis=0)
            row["codex_pos"] = (cs >= 4).mean(axis=0)
            for k, table in scores.items():
                p = table[key]
                assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
                row[k] = p @ np.arange(1.0, 6)
                row[k + "_pos"] = p[:, 3:].sum(axis=1)
            kept.append(row)
    return kept


def arrangements(left, right, strict=True):
    """Four independent people, returned as source-left,source-right,target-left,target-right."""
    for a, b, c, d in itertools.product(left, right, left, right):
        valid = len({a, b, c, d}) == 4 if strict else {a, b}.isdisjoint({c, d})
        if valid:
            yield a, b, c, d
