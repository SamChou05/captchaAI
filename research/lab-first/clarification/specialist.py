"""Train two inexpensive click predictors on disjoint Bing query families."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, family, groups, reserve


def answer_features(q, answer):
    query = q.split()
    words = answer.split()
    n = len(set(query) & set(words))
    return [
        len(answer),
        len(words),
        len(answer) / max(len(q), 1),
        n / len(query),
        n / max(len(words), 1),
        int(q in answer),
        int(answer in q),
        int(answer.startswith(q)),
        int(any(c.isdigit() for c in answer)),
    ]


def examples(data, task):
    for q, menus in data.items():
        freq = Counter(v for m in menus for v in m["options"])
        maximum = max(s["engagement"] for s in menus)
        for m in menus:
            ops = m["options"]
            n = len(ops)
            common = [
                n,
                len(m["question"]),
                len(m["question"].split()),
                int("?" in m["question"]),
                len(q),
                len(q.split()),
                len(set(ops)),
                len(menus),
            ]
            attrs = [answer_features(q, v) + [freq[v] / len(menus)] for v in ops]
            means = np.mean(attrs, axis=0).tolist()
            if task == "pane":
                text = " ".join([m["question"], *ops])
                x = common + means + attrs[0] + [max(freq[v] for v in ops)]
                yield m["id"], x, text, float(m["engagement"] == maximum)
            elif m["engagement"] and abs(sum(m["ctr"]) - 1) < 1e-4:
                for k, (v, values) in enumerate(zip(ops, attrs, strict=True)):
                    x = (
                        common
                        + means
                        + values
                        + [k, k / (n - 1), sum(len(a) for a in ops[:k])]
                    )
                    yield m["id"] + str(k), x, v, m["ctr"][k]


def matrix(data, task):
    ids, features, text, y = zip(*examples(data, task))
    h = HashingVectorizer(n_features=2**16, ngram_range=(1, 2), alternate_sign=False)
    return ids, np.array(features, dtype=np.float32), h.transform(text), np.array(y)


def fit_predict(train, targets, tasks):
    assert not {family(q) for q in train} & {family(q) for q in targets}
    out = {}
    for task in tasks:
        _, x, bow, y = matrix(train, task)
        ids, t, b, _ = matrix(targets, task)
        reg = HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=15,
            l2_regularization=5,
            learning_rate=0.08,
            random_state=416,
            early_stopping=False,
        )
        structural = reg.fit(x, y).predict(t)
        lexical = Ridge(alpha=4, solver="lsqr", max_iter=100).fit(bow, y).predict(b)
        out[task] = {
            k: [g, l] for k, g, l in zip(ids, structural, lexical, strict=True)
        }
        print(task, len(train), len(x), len(t), flush=True)
    return out


def main():
    duo, all_data = groups("click"), groups("explore")
    fresh = reserve(duo, all_data)
    ban = {family(q) for q in [*duo, *fresh]}
    train = {q: v for q, v in all_data.items() if family(q) not in ban}
    targets = duo | {q: all_data[q] for q in fresh}
    out = fit_predict(train, targets, ("pane", "option"))
    (ROOT / "specialist.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
