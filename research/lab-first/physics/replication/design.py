"""Construct independent roles and baseline scores before computing preference accuracy."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from cohorts import arrangements

AXES = ("PTV", "persistence", "SA")
AUTOS = ("phyjudge", "qwen", "answers", "replicate", "codex")


@dataclass
class Responses:
    ids: np.ndarray
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    users: np.ndarray

    def subset(self, mask):
        return type(self)(
            self.ids[mask],
            self.source[mask],
            self.target[mask],
            self.weight[mask],
            self.users[mask],
        )

    @property
    def margin(self):
        return self.target[:, 0] - self.target[:, 1]

    @property
    def timing(self):
        return self.source[:, 0, 0] - self.source[:, 1, 0]


def targets(a, b, role):
    if role == "consensus":
        for s, t in product(a, b):
            if s == t:
                continue
            p = [v for u, v in a.items() if u not in {s, t}]
            q = [v for u, v in b.items() if u not in {s, t}]
            if min(len(p), len(q)) >= 2:
                # Average all independent evaluators' summed scores for each candidate.
                yield (a[s], b[t]), (np.mean(p) * 3, np.mean(q) * 3), (s, t, -1, -1)
    elif role == "evalonly":
        # No new human rating is used here. Fit model-only controls with more historical examples.
        for u, v in product(a, b):
            if u != v:
                yield (
                    (np.zeros(3), np.zeros(3)),
                    (a[u].sum(), b[v].sum()),
                    (-1, -1, u, v),
                )
    else:
        for s, t, u, v in arrangements(a, b, role == "strict"):
            yield (a[s], b[t]), (a[u].sum(), b[v].sum()), (s, t, u, v)


def sample(rows, mask=None, blocked=(), role="strict"):
    n = len(rows) // 2
    all_pairs = zip(rows[::2], rows[1::2])
    block = set(blocked)
    observations = []
    for i, (a, b) in enumerate(all_pairs):
        if mask is not None and not mask[i]:
            continue
        v = {k: x for k, x in a["votes"].items() if k not in block}
        w = {k: x for k, x in b["votes"].items() if k not in block}
        for source, target, users in targets(v, w, role):
            observations.append((i, source, target, users))
    ids, src, tgt, users = map(np.asarray, zip(*observations))
    weights = 1.0 / np.bincount(ids, minlength=n)[ids]
    return Responses(ids, src, tgt, weights, users.astype(int))


def columns(rows):
    n = len(rows) // 2
    models = [k for k in AUTOS if k in rows[0]]
    data = {k: np.stack([r[k] for r in rows]).reshape(n, 2, 3) for k in models}
    if "qwen" in data:
        data["mean"] = (data["phyjudge"] + data["qwen"] + data["codex"]) / 3
        data["external"] = (data["qwen"] + data["codex"]) / 2
    return data


def delta(v):
    return v[:, 0] - v[:, 1]


def diff(values):
    return delta(values.sum(axis=2))


def fixed(cols):
    mean = cols["mean"]
    output = {k: diff(v) for k, v in cols.items()}
    other = delta(mean[:, :, 1:].sum(axis=2))
    output["drop"] = other
    for model in AUTOS:
        d = delta(cols[model][:, :, 0])
        output["time_" + model] = d
        output["swap_" + model] = other + d
    output["larger"] = -np.ones(len(mean))
    output["smaller"] = np.ones(len(mean))
    return output


def families(rows):
    return np.array([r["family"] for r in rows[::2]])


def tags(rows):
    return np.array([r["group"] for r in rows[::2]])


def blocked_workers(rows, mask):
    return set().union(
        *(r["votes"].keys() for r, include in zip(rows, np.repeat(mask, 2)) if include)
    )


def partitions(rows, discovery):
    main, original = tags(rows), tags(discovery)
    ids = np.unique(np.r_[main, original])
    np.random.default_rng(63140).shuffle(ids)
    for chunk in np.array_split(ids, 5):
        test = np.isin(main, chunk)
        past = np.isin(original, chunk)
        blocked = blocked_workers(rows, test)
        yield test, ~past, blocked
