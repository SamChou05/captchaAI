"""Replay small command changes for the generic head filter."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import DIRECTIONS, EXCLUDE, GRID, GRID_INDEX, angle, annotated, cart
from verify import BOUND, bootstrap, diff


def inputs():
    data = []
    for r in annotated():
        if r["method"] == "g" and r["sentence"] not in EXCLUDE:
            person = int(r["listener"][1:])
            index = r["index"]
            human = cart(float(r["chosen_az"]), float(r["chosen_el"]))
            data.append([person, index, r["voice"], r["sentence"], human])
    p, i, v, s, h = map(np.asarray, zip(*data))
    p = np.unique(p, return_inverse=True)[1]
    bank = np.load("specialist.npz")
    points = bank["points"][bank["heads"] == 31][0]
    risk = angle(points[None, :, :, :], DIRECTIONS[:, None, None, :])
    accepted = points[:, :, 1] * DIRECTIONS[:, 1, None] > 0
    bayes = risk.mean(-1)
    conditional = ((risk * accepted[None]).sum(-1) + bayes) / (
        1 + accepted.sum(-1)[None]
    )
    np.savez_compressed(
        "steer.npz",
        person=p,
        index=i,
        voice=v,
        sentence=s,
        human=h,
        bayes=bayes,
        condition=conditional,
    )


def estimate(x, y, tr, tst, penalty=0.1):
    # Batch over different random draws.
    inputs = x[tr]
    mu = inputs.mean(axis=1, keepdims=True)
    sd = inputs.std(axis=1, keepdims=True).clip(0.05)
    a = (inputs - mu) / sd
    b = (x[tst] - mu) / sd
    gram = a.swapaxes(1, 2) @ a + np.eye(inputs.shape[-1]) * (tr.shape[1] * penalty)
    w = np.linalg.solve(gram, a.swapaxes(1, 2) @ y)
    return b @ w + y.mean(axis=1, keepdims=True)


def cases(data, site):
    idx = data["index"]
    p = data["person"]
    q = DIRECTIONS[idx]
    gate = abs(q[:, 1]) >= BOUND
    eligible = gate if site == "side" else np.ones(len(p), bool)
    for k in np.flatnonzero(eligible):
        a, e = GRID[idx[k]]
        nearby = [
            (a, e),
            ((a - 40) % 360, e),
            ((a + 40) % 360, e),
            (a, e - 30),
            (a, e + 30),
        ]
        options = [GRID_INDEX[t] for t in nearby if t in GRID_INDEX]
        get = np.flatnonzero((p == p[k]) & np.isin(idx, options) & eligible)
        if site == "side":
            get = get[q[get, 1] * q[k, 1] > 0]
        get = np.r_[k, get[get != k]]
        if len(get) < 2:
            continue
        allowed = eligible.copy()
        for name in ["index", "voice", "sentence"]:
            allowed &= ~np.isin(data[name], data[name][get])
        other = np.flatnonzero(allowed & (p != p[k]))
        personal = np.flatnonzero(allowed & (p == p[k]))
        assert len(other) >= 128 and len(personal) >= 8, (
            site,
            k,
            len(personal),
            len(other),
        )
        yield k, get, other, personal


def solve(data, site):
    rng = np.random.default_rng(84329)
    idx = data["index"]
    q = DIRECTIONS[idx]
    h = data["human"]
    i, j = np.triu_indices(3)
    x = np.column_stack([q, q[:, i] * q[:, j]])
    passed = h[:, 1] * q[:, 1] > 0
    records = []
    scores = defaultdict(list)
    counts = []
    change = defaultdict(list)
    for k, get, others, own in cases(data, site):
        human = angle(h, q[k])
        synth = data["bayes"][idx[k], idx]
        conditional = data["condition"][idx[k], idx]
        y = np.column_stack([human, synth, conditional])
        tr = np.array([rng.choice(others, 128, replace=False) for _ in range(20)])
        fitted = estimate(x, y[tr], tr, get)
        risks = {
            "population": fitted[:, :, 0],
            "synthetic": fitted[:, :, 1],
            "residual": synth[get] + fitted[:, :, 0] - fitted[:, :, 1],
        }
        if site == "side":
            retained = []
            for v in tr:
                use = v[passed[v]][None]
                counts.append(use.shape[-1])
                retained.append(estimate(x, y[use], use, get)[0])
            res = np.stack(retained)
            risks["passed"] = res[:, :, 0]
            risks["passed_conditional"] = res[:, :, 2]
        first = tr[:, :120]
        for which, last in [
            (
                "personal",
                np.array([rng.choice(own, 8, replace=False) for _ in range(20)]),
            ),
            ("other8", tr[:, 120:]),
        ]:
            test = np.concatenate([np.tile(get, (len(last), 1)), last], axis=1)
            pred = estimate(x, y[first, :1], first, test)
            delta = y[last, :1] - pred[:, -8:]
            risks[which] = (
                pred[:, : len(get)] + estimate(q, delta, last, get, penalty=1)
            ).squeeze(-1)
        choices = {
            "unchanged": np.array([0]),
            "specialist": np.array([synth[get].argmin()]),
            "lateral": np.array([(q[get, 1] * q[k, 1]).argmax()]),
        }
        choices.update({c: v.argmin(-1) for c, v in risks.items()})
        for key, v in choices.items():
            scores[key].append(human[get[v]])
            change[key].append((v != 0).mean())
        records.append(k)
    return records, scores, change, counts


def report(data, site):
    k, raw, shift, counts = solve(data, site)
    p = data["person"][k]
    w = bootstrap(p, data["index"][k])
    cluster = bootstrap(p, np.zeros(len(k)))
    output = {
        "decisions": len(k),
        "mean_accepted": float(np.mean(counts)) if counts else 128,
        "fraction_changed": {v: np.mean(y) for v, y in shift.items()},
    }
    for metric in ["angular_error", "precision"]:
        val = {}
        for key, arr in raw.items():
            v = np.asarray(arr)
            val[key] = (v if metric == "angular_error" else (v < 45)).mean(axis=1)
        cmp = {}
        for key in ["population", "residual", "personal", "passed"]:
            if key not in val:
                continue
            controls = ["unchanged", "specialist", "lateral", "synthetic"]
            if key == "personal":
                controls += ["population", "other8"]
            if key == "passed":
                controls += ["passed_conditional"]
            for control in controls:
                cmp[key + "_minus_" + control] = val[key] - val[control]
        output[metric] = {
            "scores": {name: v.mean() for name, v in val.items()},
            "differences": {name: diff(v, w) for name, v in cmp.items()},
            "listener_only": {name: diff(v, cluster) for name, v in cmp.items()},
            "person_scores": {
                name: [v[p == i].mean() for i in np.unique(p)]
                for name, v in val.items()
            },
        }
    return output


def main():
    d = dict(np.load("steer.npz"))
    out = {key: report(d, key) for key in ["full", "side"]}
    Path("steering.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
