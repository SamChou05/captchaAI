"""Session order and exact-identity reference panels for public triplets."""

import json
import sys
from collections import Counter, defaultdict

import numpy as np

from extract import ROOT

BUDGETS = (2, 5, 10)


def dataset(name):
    x = np.load(ROOT / "responses.npz")[name]
    who, block, trial = x[:, :3].T
    stim = x[:, 3:6]
    choice = x[:, 6]
    sec = x[:, 7] / 1000.0
    ordered = np.sort(stim, axis=1)
    _, key = np.unique(ordered, axis=0, return_inverse=True)
    types = 1 + (np.diff(ordered, axis=1) != 0).sum(axis=1)
    regular = types == 3
    assert np.isin(types, [1, 2, 3]).all() and np.all(
        (stim == choice[:, None]).any(axis=1)
    )
    assert (sec > 0).all() and np.isfinite(sec).all()
    ix = np.zeros(len(x), int)
    position = ix.copy()
    family = ix.copy()
    duplicates = np.zeros(len(x), bool)
    members = defaultdict(set)
    for person in np.unique(who):
        k = np.where(who == person)[0]
        assert (np.diff(block[k] * 100 + trial[k]) > 0).all()
        ix[k] = np.arange(len(k))
        position[k] = np.cumsum(regular[k])
        items = k[regular[k]]
        family[k] = key[items[0]]
        for j in items:
            duplicates[j] = person in members[key[j]]
            members[key[j]].add(person)
    fresh = regular & ~duplicates
    groups = defaultdict(list)
    for j in np.flatnonzero(fresh):
        groups[key[j]].append(j)
    prob = np.full(len(x), np.nan)
    consensus = prob.copy()
    size = np.zeros(len(x), int)
    for ids in groups.values():
        if len(ids) < 2:
            continue
        vs = choice[ids]
        for j in ids:
            ref = vs[who[ids] != who[j]]
            assert len(ref) == len(ids) - 1
            size[j] = len(ref)
            prob[j] = np.mean(ref == choice[j])
            v, n = Counter(ref).most_common(1)[0]
            if len(ref) >= 2 and n > len(ref) / 2:
                consensus[j] = float(v == choice[j])
    return {
        "raw": x,
        "who": who,
        "block": block,
        "trial": trial,
        "item": key,
        "first_item": family,
        "choice": choice,
        "sec": sec,
        "index": ix,
        "position": position,
        "standard": regular,
        "fresh": fresh,
        "groups": groups,
        "types": types,
        "dupes": duplicates,
        "peer": prob,
        "consensus": consensus,
        "n_peer": size,
    }


def groups(values):
    keys, idx = np.unique(values, return_inverse=True)
    k = len(keys)
    rng = np.random.default_rng(190510)
    w = (
        rng.multinomial(k, np.ones(k) / k, 5000).astype(float)
        if k
        else np.empty((5000, 0))
    )
    return idx, w


def mean_estimate(value, unit):
    value = np.asarray(value, float)
    if not len(value):
        return {"mean": None, "ci95": None, "clusters": 0}
    idx, w = groups(unit)
    calc = (w @ np.bincount(idx, weights=value)) / (w @ np.bincount(idx))
    return {
        "mean": float(value.mean()),
        "ci95": np.quantile(calc, [0.025, 0.975]).tolist() if w.shape[1] >= 2 else None,
        "clusters": w.shape[1],
    }


def save(file, info):
    p = ROOT / file
    if "--check" in sys.argv:

        def eq(r, s):
            if isinstance(r, dict):
                assert r.keys() == s.keys()
                for k, v in r.items():
                    eq(v, s[k])
            elif r is None:
                assert s is None
            else:
                np.testing.assert_allclose(r, s, atol=1e-7)

        eq(info, json.loads(p.read_text()))
    else:
        p.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
