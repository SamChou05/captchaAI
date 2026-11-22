"""Single-rater decision and supervised transfer on held-out PhyGround users."""

import itertools
import json
from pathlib import Path

import numpy as np

from pq import pick, verify_first


def load():
    data = json.loads(Path("manifest.json").read_text())
    q = {
        (x["id"], x["kind"]): x
        for x in map(json.loads, Path("qwen.jsonl").read_text().splitlines())
    }
    assert len(q) == 256 and len(data) == 128
    for r in data:
        r["y"] = {a: int(s["SA"]) for a, s in r["votes"].items()}
        assert all(1 <= v <= 5 for v in r["y"].values())
        r["event"] = q[r["id"], "event"]["score"]
        r["sa"] = q[r["id"], "adherence"]["score"]
        r["sa_yes"] = sum(q[r["id"], "adherence"]["probs"][3:])
    return data


def ci(v):
    v = np.array(v)
    rng = np.random.default_rng(32581)
    samples = rng.integers(len(v), size=(5000, len(v)))
    means = v[samples].mean(axis=1)
    return np.round([np.mean(v), *np.quantile(means, [0.025, 0.975])], 4).tolist()


def aggregate(data, pairs):
    result = {}
    for subset in ["all", "disputed"]:
        group = [r for r in data if subset == "all" or r["disputed"]]
        if not group:
            continue
        measures = {}
        for name in group[0]["scores"]:
            measures[name] = np.array([r["scores"][name] for r in group])
        result[subset] = {
            "prompts": len(group),
            "mean": {k: round(v.mean(), 4) for k, v in measures.items()},
            "gains": {
                a + "_minus_" + b: ci(measures[a] - measures[b]) for a, b in pairs
            },
        }
    return result


def prior(data, test, model):
    # Other prompt ratings, excluding every test respondent.
    forbidden = set().union(*(set(x["y"]) for x in test))
    scores = [
        v
        for r in data
        if r["prompt_id"] != test[0]["prompt_id"] and r["model"] == model
        for k, v in r["y"].items()
        if k not in forbidden
    ]
    return np.mean(scores)


def same_items(data):
    targets = []
    agreement = []
    omitted = []
    for start in range(0, len(data), 4):
        rows = [r for r in data[start : start + 4] if len(r["y"]) >= 2]
        assert len(rows) >= 2
        event = np.array([x["event"] for x in rows])
        sa = np.array([x["sa"] for x in rows])
        predicted_yes = np.array([x["sa_yes"] for x in rows])
        base = np.array(
            [prior(data, data[start : start + 4], x["model"]) for x in rows]
        )
        # Compare a fixed blend of Qwen event + Qwen SA.
        joint = (event + sa) / 2
        scores = []
        acc = []
        for probes in itertools.product(*(x["y"] for x in rows)):
            holdout = [[v for k, v in r["y"].items() if k not in probes] for r in rows]
            if any(not x for x in holdout):
                continue
            t = np.array([np.mean(v) for v in holdout])
            y = np.array([r["y"][k] for r, k in zip(rows, probes)])
            b = (y >= 4).astype(float)
            signals = {
                "human": y,
                "human_bit": b,
                "event": event,
                "sa": sa,
                "joint": joint,
                "human_bit_joint_tie": 2 * b + joint,
                "human_blend": (y - 1) / 4 + joint,
                "prior": base,
                "uniform": np.zeros(len(t)),
                "oracle": t,
            }
            rank = {m: pick(v) @ t for m, v in signals.items()}
            rank["human_gate1"] = verify_first(sa, b) @ t
            rank["event_gate1"] = verify_first(sa, event >= 0.5) @ t
            scores.append(rank)
            frac = np.array([np.mean(np.array(h) >= 4) for h in holdout])
            votes = {
                "human": b,
                "event": event >= 0.5,
                "sa": predicted_yes >= 0.5,
                "yes": np.ones(len(t)),
                "no": np.zeros(len(t)),
            }
            acc.append(
                {m: np.where(obs, frac, 1 - frac).mean() for m, obs in votes.items()}
            )
        if not scores:
            omitted.append(rows[0]["prompt_id"])
            continue
        meta = {
            "prompt_id": rows[0]["prompt_id"],
            "n": len(rows),
            "draws": len(scores),
            "disputed": bool(event.argmax() != sa.argmax()),
        }
        for container, draws in [(targets, scores), (agreement, acc)]:
            flat = {k: np.mean([e[k] for e in draws]) for k in draws[0]}
            container.append(dict(scores=flat, **meta))
    compare = [
        ("human", "sa"),
        ("human", "event"),
        ("human", "prior"),
        ("human_bit", "sa"),
        ("human_bit_joint_tie", "joint"),
        ("human_blend", "joint"),
        ("human_gate1", "sa"),
        ("human_gate1", "event_gate1"),
        ("human", "joint"),
    ]
    return {
        "eligible": sum(x["n"] for x in targets),
        "omitted": omitted,
        "prompts": targets,
        "utility": aggregate(targets, compare),
        "agreement": aggregate(
            agreement, [("human", "event"), ("human", "sa"), ("human", "no")]
        ),
    }


def ridge(x, y, q):
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(0.05)
    offset = y.mean(axis=0)
    x = (x - center) / scale
    q = (q - center) / scale
    gram = x.T @ x + len(x) * 0.1 * np.eye(x.shape[1])
    return q @ np.linalg.solve(gram, x.T @ (y - offset)) + offset


def train(data):
    sa = np.array([r["sa"] for r in data])
    event = np.array([r["event"] for r in data])
    x = np.column_stack([np.tile(np.eye(4), (32, 1)), sa, event])
    ids = np.arange(128).reshape(32, 4)
    ratings = np.array([np.mean(list(r["y"].values())) for r in data])
    rng = np.random.default_rng(19860)
    columns = ["human", "human_bit", "sa", "sa_bit", "event", "event_bit"]
    values = np.full((64, 128, len(columns)), np.nan)
    split = rng.permutation(32)
    for fold in range(4):
        held = ids[split[fold::4]].ravel()
        forbidden = {k for i in held for k in data[i]["y"]}
        learn = {}
        for j, r in enumerate(data):
            labels = [v for k, v in r["y"].items() if k not in forbidden]
            if j not in held and labels:
                learn[j] = labels
        for rep in range(len(values)):
            items = rng.choice(list(learn), size=32, replace=False)
            z = np.array([rng.choice(learn[j]) for j in items])
            y = np.column_stack(
                [
                    (z - 1) / 4,
                    z >= 4,
                    sa[items],
                    sa[items] >= 0.625,
                    event[items],
                    event[items] >= 0.5,
                ]
            )
            values[rep, held, :] = ridge(x[items], y, x[held])
    assert np.isfinite(values).all()
    output = []
    for idx in ids:
        scores = {
            name: np.mean([pick(draw) @ ratings[idx] for draw in values[:, idx, k]])
            for k, name in enumerate(columns)
        }
        pri = np.array(
            [prior(data, [data[j] for j in idx], data[i]["model"]) for i in idx]
        )
        scores.update(
            {
                "direct_sa": pick(sa[idx]) @ ratings[idx],
                "direct_event": pick(event[idx]) @ ratings[idx],
                "direct_joint": pick(sa[idx] + event[idx]) @ ratings[idx],
                "prior": pick(pri) @ ratings[idx],
                "oracle": max(ratings[idx]),
            }
        )
        output.append(
            {
                "prompt_id": data[idx[0]]["prompt_id"],
                "scores": scores,
                "disputed": bool(event[idx].argmax() != sa[idx].argmax()),
            }
        )
    contrasts = [
        ("human", "sa"),
        ("human", "event"),
        ("human", "direct_joint"),
        ("human_bit", "sa_bit"),
        ("human_bit", "event_bit"),
        ("human", "prior"),
        ("human_bit", "prior"),
    ]
    return aggregate(output, contrasts)


def main():
    data = load()
    res = {
        "prompts": 32,
        "clips": len(data),
        "people": len(set().union(*(set(r["y"]) for r in data))),
        "ratings": sum(len(x["y"]) for x in data),
        "onsite": same_items(data),
        "learn": train(data),
    }
    Path("ground_results.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
