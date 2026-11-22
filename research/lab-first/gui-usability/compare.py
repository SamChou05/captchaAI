"""Compare human and synthetic preferences using published BetterApp splits."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def comparisons(rows):
    votes = defaultdict(list)
    for i, row in enumerate(rows):
        key = tuple(sorted((row["first"], row["second"])))
        votes[key].append(i)
    keys = sorted(votes)
    indices = [votes[pair] for pair in keys]
    first = [idx[0] for idx in indices]
    orientation = np.array([1 if row["first"] < row["second"] else -1 for row in rows])
    assert all(len({rows[j]["split"] for j in ids}) == 1 for ids in indices)
    return keys, indices, first, orientation


def scaled(x, train):
    scale = np.sqrt(np.mean(np.sum(x[train] ** 2, axis=1)))
    return x / scale


def collect():
    from data import channels, src

    rows = json.loads(Path("clean/items.json").read_text())
    pairs, indices, first, orientation = comparisons(rows)
    group = channels(rows)
    split = np.array([r["split"] for r in rows])
    a = np.array([src(r["first_file"]) for r in rows])
    b = np.array([src(r["second_file"]) for r in rows])
    is_generated = a == "images/mixtral"
    assert np.all(is_generated == (b == "images/mixtral"))
    pair_of_row = np.zeros(len(rows), dtype=int)
    for j, ids in enumerate(indices):
        pair_of_row[ids] = j
    train = np.flatnonzero(split[first] == "train")
    test = np.flatnonzero(split == "test")
    methods = {}
    scores = {}
    for i, model in enumerate(("pretrain", "synthetic", "designer")):
        clip = np.load(f"model{i}.npz")
        for field in ("visual", "caption", "caption_good"):
            methods[model + "_" + field] = np.sign(clip[field][test])[None, :]
        if model == "synthetic":
            margin = clip["visual"][first] * orientation[first]
            diff = clip["diff"][first] * orientation[first, None]
    base = np.column_stack((scaled(diff, train), scaled(margin[:, None], train)))
    kernel = base @ base.T
    qwen = {
        tuple(r[:2]): r[2:]
        for r in map(json.loads, Path("qwen.jsonl").read_text().splitlines())
    }
    logits = np.array([qwen.get(p, (np.nan, np.nan)) for p in pairs])
    qmargin = (logits[:, 0] - logits[:, 1]) / 2
    subsets = {
        "all": np.ones(len(rows), bool),
        "generated": is_generated,
        "VINS": ~is_generated,
        "same_source": a == b,
    }
    assert np.isfinite(qmargin[pair_of_row[test]]).all()
    qsign = np.sign(qmargin)[pair_of_row]
    methods["qwen"] = (orientation[test] * qsign[test])[None, :]
    subsets["disagreement"] = np.sign(margin)[pair_of_row] != qsign
    order = np.sign(logits[pair_of_row[test]])
    scores["qwen_order_consistency"] = float(np.mean(order[:, 0] != order[:, 1]))
    by_order = (order[:, 0] - order[:, 1]) / 2
    methods["qwen_single_order_mean"] = (orientation[test] * by_order)[None, :]
    rng = np.random.default_rng(20325)
    for trial in range(200):
        picked = rng.choice(train, 64, replace=False)
        human = np.array([orientation[rng.choice(indices[j])] for j in picked])
        labels = {"human": human, "synthetic": np.sign(margin[picked])}
        if trial == 0:
            assert np.isfinite(qmargin[picked]).all()
            labels["qwen"] = np.sign(qmargin[picked])
        ktrain = kernel[np.ix_(picked, picked)] + np.eye(64)
        pred = kernel[np.ix_(pair_of_row[test], picked)] @ np.linalg.solve(
            ktrain, np.column_stack(list(labels.values()))
        )
        for idx, label in enumerate(labels):
            values = np.sign(pred[:, idx]) * orientation[test]
            if trial == 0:
                methods["first_" + label] = values[None, :]
            if label != "qwen":
                methods.setdefault("average_" + label, []).append(values)
    methods = {name: np.asarray(a, dtype="float32") for name, a in methods.items()}
    scores["votes_train_test"] = [int(sum(split == s)) for s in ("train", "test")]
    scores["pairs_train_test"] = [len(train), len(np.unique(pair_of_row[test]))]
    scores["image_components_test"] = len(np.unique(group[test]))
    known = [
        orientation[ids] for ids in indices if len(ids) > 1 and split[ids[0]] == "test"
    ]
    scores["repeated_test_pairs"] = len(known)
    scores["conflicting_test_pairs"] = sum(len(set(v)) > 1 for v in known)
    scores["mean_intervote_agreement_repeated_pairs"] = float(
        np.mean(
            [np.mean((v[:, None] == v)[np.tril_indices(len(v), -1)]) for v in known]
        )
    )
    scores["distinct_repeated_test_votes"] = sum(len(v) for v in known)
    return (
        scores,
        methods,
        {k: v[test] for k, v in subsets.items()},
        group[test],
        pair_of_row[test],
    )


def summarize(scores, methods, subsets, group, pair):
    scores = dict(scores)
    scores["subsets"] = {}
    matrices = {name: ((m + 1) * 0.5).astype("float64") for name, m in methods.items()}
    pairs = [
        ("designer_" + field, "synthetic_" + field)
        for field in ("visual", "caption", "caption_good")
    ]
    pairs.extend(
        [
            ("first_human", "first_qwen"),
            ("first_human", "first_synthetic"),
            ("average_human", "average_synthetic"),
            ("average_human", "synthetic_visual"),
            ("average_human", "pretrain_visual"),
        ]
    )
    for subset, mask in subsets.items():
        _, ids, multiplicities = np.unique(
            pair[mask], return_inverse=True, return_counts=True
        )
        per_pair = 1 / multiplicities[ids]
        _, cluster = np.unique(group[mask], return_inverse=True)
        n = len(set(cluster))
        rng = np.random.default_rng(51565)
        loads = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        denom = loads @ np.bincount(cluster)
        result = {
            "ratings": int(mask.sum()),
            "pairs": len(multiplicities),
            "groups": n,
            "methods": {},
            "differences": {},
        }
        by_method = {}
        for name, raw in matrices.items():
            data = raw[:, mask]
            acc = data.mean(axis=1)
            by_method[name] = data.mean(axis=0)
            result["methods"][name] = {
                "agreement": float(acc.mean()),
                "macro_pair": float(np.average(data.mean(axis=0), weights=per_pair)),
                "draws": len(acc),
                "first_draw": float(acc[0]),
                "sd_across_draws": float(acc.std()),
            }
        for left, right in pairs:
            delta = by_method[left] - by_method[right]
            boots = loads @ np.bincount(cluster, delta) / denom
            result["differences"][left + " vs " + right] = {
                "delta": float(delta.mean()),
                "ci": np.quantile(boots, [0.025, 0.975]).tolist(),
            }
        scores["subsets"][subset] = result
    return scores


if __name__ == "__main__":
    import sys

    if "--replay" in sys.argv:
        cached = np.load("test_predictions.npz")
        metadata = json.loads(str(cached["metadata"]))
        methods = {k[2:]: cached[k] for k in cached if k.startswith("m_")}
        subsets = {k[2:]: cached[k] for k in cached if k.startswith("s_")}
        table = summarize(metadata, methods, subsets, cached["group"], cached["pair"])
    else:
        metadata, methods, subsets, group, pair = collect()
        arrays = {"m_" + k: v.astype("int8") for k, v in methods.items()}
        arrays.update({"s_" + k: v for k, v in subsets.items()})
        np.savez_compressed(
            "test_predictions.npz",
            metadata=json.dumps(metadata),
            group=group,
            pair=pair,
            **arrays,
        )
        table = summarize(metadata, methods, subsets, group, pair)
    print(json.dumps(table, indent=2))
