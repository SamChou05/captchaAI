"""Agreement with a disjoint respondent or a unanimous reference panel."""

import itertools
import json
from pathlib import Path

import numpy as np

from learn import basis, getdata, group, labels, matrices


def unique(groups, minimum):
    repeat = []
    for g in groups:
        d = {}
        for x in g:
            d.setdefault(x[4], x)
        if len(d) >= minimum:
            repeat.append(np.array(list(d.values())))
    return repeat


def score(groups, preds, minimum):
    store = []
    for i, responses in enumerate(groups):
        y = labels(responses)
        n = len(y)
        if n <= minimum:
            continue
        opts = []
        for selected in itertools.combinations(range(n), minimum):
            answer = y[list(selected)]
            if len(set(answer)) == 1:
                key = answer[0]
                rest = np.delete(y, selected)
                correct = (rest == key).mean()
                human = correct
                response = [1.0, human, *(float(p[i] == key) for p in preds.values())]
            else:
                response = [0.0] * (len(preds) + 2)
            opts.append(response)
        res = np.mean(opts, axis=0)
        hard = bool(preds["auto"][i] != preds["pose"][i])
        store.append((hard, res))
    output = {}
    names = ["human", *preds]
    for name in ["all", "disputed"]:
        group = [v for hard, v in store if name == "all" or hard]
        if not group:
            continue
        nums = np.mean(group, axis=0)
        if nums[0] == 0:
            continue
        output[name] = {
            "triples": len(group),
            "accept_panel_fraction": round(nums[0], 4),
            "agreement": dict(zip(names, (nums[1:] / nums[0]).round(4))),
        }
    return output


def leaveout(k, train, groups):
    # Hold out every evaluation video and its raters for each block of eight
    # repeated triplets. Unlabeled training-set feature scaling is shared.
    out = []
    questions = matrices(train)
    x = k[questions]
    x = x - x.mean(axis=1, keepdims=True)
    y = np.eye(3, dtype=np.float32)[labels(train)] - 1 / 3
    for i in range(0, len(groups), 8):
        group = groups[i : i + 8]
        cases = np.stack([v[0] for v in group])
        people = np.unique(np.vstack(group)[:, 4])
        mask = ~np.isin(train[:, :3], cases[:, :3]).any(axis=1) & ~np.isin(
            train[:, 4], people
        )
        assert mask.sum() > 0
        vals = x[mask].reshape(-1, x.shape[-1])
        cov = vals.T @ vals + 0.1 * len(vals) * np.eye(vals.shape[-1], dtype=np.float32)
        w = np.linalg.solve(cov, vals.T @ y[mask].reshape(-1))
        out.extend((k[matrices(cases)] @ w).argmax(axis=-1))
    return np.array(out)


def main():
    rows, trials, raw, idx, _test, _truth = getdata()
    sim, _, rich = basis(raw, idx)
    groups = unique(group(trials["train"]), 3)
    ix = matrices(np.array([v[0] for v in groups]))
    preds = {
        ("human_caption" if k == "human" else k): s[ix].argmax(axis=-1)
        for k, s in sim.items()
    }
    preds["learned"] = leaveout(rich, trials["train"], groups)
    results = {"train_panels": {k: score(groups, preds, k) for k in [1, 2, 3, 4]}}
    groups = unique(group(trials["new_test"]), 2)
    ids = np.array([g[0] for g in groups])
    ix = matrices(ids)
    preds = {
        ("human_caption" if k == "human" else k): s[ix].argmax(axis=-1)
        for k, s in sim.items()
    }
    # Test stimuli fully separate from the 147 training clips.
    tr = trials["train"].copy()
    tr[:, 4] += 1e5
    preds["learned"] = leaveout(rich, tr, groups)
    query = {
        tuple(r["triple"]): np.argmax(np.mean(r["scores"], axis=0))
        for r in map(json.loads, Path("direct.jsonl").read_text().splitlines())
    }
    if len(query) == 135:
        preds["qwen_direct"] = [
            query[tuple(rows[int(x)]["id"] for x in row[:3])] for row in ids
        ]
    results["new_repeats"] = score(groups, preds, 1)
    Path("consensus.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
