"""Train an element-risk readout on one projected answer per donor image."""

import json

import numpy as np
from assess import select
from common import Summary, projected, read, top


def sample_targets(r, rng):
    m = len(r["words"])
    choices = np.eye(m + 1)[:, 1:]
    y = r["missed"][rng.integers(len(r["missed"]))]
    human = rng.choice(projected(y))
    # Direct Qwen choice is a probability on no issue plus the named words.
    q = r["qwen_dist"][1:]
    codex = choices[r["codex_choice"]]
    forced = (q / max(q.sum(), 1e-12) + r["estimates"]["codex"]) / 2
    return {
        "human": choices[human],
        "codex": codex,
        "qwen": q,
        "mix": (q + codex) / 2,
        "human_bit_auto_word": forced * bool(human),
        "human_bit_random_word": np.full(m, bool(human) / m),
        "full": y,
    }


def predict(records, train, hold, rng):
    # Fit a shared ridge head for P(word receives the mark). The outcome is
    # zero for untapped elements, even where the exhaustive rater flagged them.
    x = np.vstack([records[i]["x"] for i in train])
    xt = np.vstack([records[i]["x"] for i in hold])
    w = np.concatenate(
        [np.full(len(records[i]["x"]), 1 / len(records[i]["x"])) for i in train]
    )
    w /= w.sum()
    labels = [sample_targets(records[i], rng) for i in train]
    names = list(labels[0])
    y = np.vstack([np.column_stack(list(item.values())) for item in labels])
    center = w @ x
    scale = np.sqrt(w @ ((x - center) ** 2)).clip(0.1)
    x = (x - center) / scale
    yt = w @ y
    lhs = (x.T * w) @ x + np.eye(x.shape[1]) * 0.1
    beta = np.linalg.solve(lhs, (x.T * w) @ (y - yt))
    output = ((xt - center) / scale) @ beta + yt
    offset = 0
    for i in hold:
        r = records[i]
        n = len(r["words"])
        r["scores"] = {k: output[offset : offset + n, j] for j, k in enumerate(names)}
        offset += n
    assert offset == len(output)


def run(records, budget):
    folds = np.array([r["fold"] for r in records])
    rng = np.random.default_rng(835)
    result = Summary(records)
    for _ in range(25):
        for f in range(5):
            all_train = np.flatnonzero(folds != f)
            test = np.flatnonzero(folds == f)
            train = rng.choice(all_train, size=budget, replace=False)
            predict(records, train, test, rng)
        for r in records:
            scores = r["scores"]
            y = r["missed"]
            skill = y.mean(0)
            tap = (y / y.sum(1, keepdims=True).clip(1)).mean(0)
            prompt = r["prompt"]
            alt = records[r["other"]]
            alt_skill = alt["missed"].mean(0)
            for name, v in scores.items():
                p = v.clip(0.0, 1.0)
                result.add(
                    "tap_brier/" + name, prompt, (p**2 - 2 * p * tap + tap).mean()
                )
                result.add("repair/" + name, prompt, top(v) @ skill)
                other = alt["scores"][name]
                result.add(
                    "focus_choice/" + name, prompt, select(v, other, skill, alt_skill)
                )
                result.add(
                    "overall_choice/" + name,
                    prompt,
                    select(v.mean(), other.mean(), skill, alt_skill),
                )
    comparisons = []
    for k in result.data:
        metric, source = k.split("/")
        if source != "human":
            comparisons.append((metric + "/human", k))
    return result.report(comparisons)


if __name__ == "__main__":
    records = read("evalmuse")
    print(
        json.dumps({b: run(records, b) for b in [32, 128]}, indent=2, allow_nan=False)
    )
