import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit

LABELS = ["friendly", "neutral", "adversarial"]


def read(path):
    return json.loads(Path(path).read_text())


def votes(row, exclude=frozenset(), qualified=True):
    return np.array(
        [
            LABELS.index(r["answer"])
            for r in row["responses"]
            if (not qualified or r["qualified"]) and r["participant"] not in exclude
        ]
    )


def phase():
    items = read("items.json")
    assert len(items) == 308
    lookup = dict(np.load("features.npz"))
    assert lookup["ids"].tolist() == [r["id"] for r in items]
    v = np.load("embeddings.npz")
    lookup["video"] = np.array([v[r["id"]] for r in items])
    q = {}
    for file in ["qwen.jsonl", "qwen_binary.jsonl"]:
        if not Path(file).exists():
            continue
        for line in Path(file).read_text().splitlines():
            r = json.loads(line)
            q[r["id"], r["kind"]] = r["probs"]
    codes = "".join(Path("codex.txt").read_text().split())
    blind = dict(
        zip(read("mapping.json"), ["FNA".index(v) for v in codes], strict=True)
    )
    for key in ["clip", "prefix", "ab", "ba"]:
        lookup["q_" + key] = np.array(
            [q.get((r["id"], key), [np.nan] * 3) for r in items]
        )
    ab = lookup["q_ab"]
    ba = lookup["q_ba"]
    lookup["binary"] = expit(
        (np.log(ab[:, 0] / ab[:, 1]) + np.log(ba[:, 1] / ba[:, 0])) / 2
    )
    for k in ["simulator", "planner", "gnn", "lstm"]:
        lookup[k] = np.array(
            [LABELS.index(r[k]) if r[k] in LABELS else -1 for r in items]
        )
    lookup["codex"] = np.array([blind.get(r["id"], -1) for r in items])
    return items, lookup


def kernel(x, ix):
    x = x.astype(float)
    scale = x[ix].std(0)
    x = (x - x[ix].mean(0)) / np.maximum(scale, 0.001)
    d = cdist(x, x, "sqeuclidean")
    width = np.median(d[np.ix_(ix, ix)])
    return np.exp(-d / max(width, 1e-6))


def predict(k, x, y, test):
    y = np.asarray(y)
    avg = np.mean(y, axis=0)
    alpha = np.linalg.solve(k[np.ix_(x, x)] + 0.1 * np.eye(len(x)), y - avg)
    return np.clip(k[np.ix_(test, x)] @ alpha + avg, 0, 1)


def fit():
    data, v = phase()
    ix = np.array([j for j, r in enumerate(data) if r["split"] == "train"])
    test = np.setdiff1d(np.arange(len(data)), ix)
    assert len(ix) == 244 and len(test) == 64
    exclude = {x["participant"] for i in test for x in data[i]["responses"]}
    human = [votes(r, exclude if i in ix else ()) == 0 for i, r in enumerate(data)]
    assert all(len(z) > 0 for z in human)
    means = np.array([z.mean() for z in human])
    votes32 = np.random.default_rng(32217)
    schedule = []
    for _ in range(100):
        idx = votes32.choice(ix, size=32, replace=False)
        observed = [votes32.choice(human[j]) for j in idx]
        schedule.append((idx, observed))
    sim = (v["simulator"] == 0).astype(float)
    planner = (v["planner"] == 0).astype(float)
    qwen = v["q_clip"][:, 0]
    assert np.isfinite(qwen).all()
    targets = np.column_stack([sim, planner, qwen, means])
    bases = {k: kernel(v[k], ix) for k in ["trajectory", "prefix", "video"]}
    bases["last"] = kernel(v["last"][:, None], ix)
    bases["visual_motion"] = (bases["video"] + bases["trajectory"]) / 2
    sources = kernel(np.column_stack([sim, planner, qwen]), ix)
    bases["operator"] = (2 * bases["visual_motion"] + sources) / 3
    bases["intent"] = kernel(sim[:, None], ix)
    result = {}
    names = ["sim", "planner", "qwen", "panel"]
    for feature, k in bases.items():
        pred = predict(k, ix, targets[ix], test)
        for j, name in enumerate(names):
            result[feature + "_" + name + "_all"] = pred[:, j][None]
        if feature in ["last", "prefix"]:
            continue
        ranks = []
        for idx, obs in schedule:
            ranks.append(predict(k, idx, np.column_stack([targets[idx], obs]), test))
        allp = np.stack(ranks)
        for j, name in enumerate(names + ["single"]):
            result[feature + "_" + name + "_32"] = allp[:, :, j]
    for name in ["planner", "simulator", "gnn", "lstm", "codex"]:
        result[name] = (v[name][test] == 0).astype(float)[None]
    result["qwen"] = qwen[test][None]
    if np.isfinite(v["binary"][test]).all():
        result["qwen_binary"] = v["binary"][test][None]
    return [data[i] for i in test], {k: x[test] for k, x in v.items()}, result
