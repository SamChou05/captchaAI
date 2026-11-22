"""Compare recorded-vs-generated human selections to a simple visual comparator."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import load
from screen import screen


def features():
    raw = json.loads(Path("descriptors.json").read_text())
    return {
        int(i): {k: np.asarray(v) for k, v in row.items()} for i, row in raw.items()
    }


def read_pairs():
    file = Path("realism.csv")
    if not file.exists():
        return {}
    packet = json.loads(Path("realism.json").read_text())
    with file.open() as f:
        responses = list(csv.reader(f))
    assert len(responses) == len(packet) == 118
    out = {}
    for k, (row, (number, answer, p)) in enumerate(
        zip(packet, responses, strict=True), 1
    ):
        assert int(number) == k and answer in ("A", "B") and 0 <= int(p) <= 100
        a, b = row["ids"]
        out[(a, b)] = float(answer == "A")
        out[(b, a)] = float(answer == "B")
    return out


def score(difference):
    return (np.sign(difference) + 1) / 2


def discriminant(x):
    # A fixed ridge-regularized paired logit. Mirroring makes side irrelevant.
    scale = np.maximum(np.sqrt((x * x).mean(axis=0)), 1e-7)
    x = x / scale
    labels = np.repeat([1, 0], len(x))
    clf = LogisticRegression(fit_intercept=False, C=1)
    clf.fit(np.vstack([x, -x]), labels)
    return clf.coef_[0] / scale


def pair_rows(c, edges, items):
    out = []
    for r, a, b in items:
        for u in [a, b]:
            win, lose, *_ = edges[r][u]
            p, g = c["meta"][u]
            out.append(
                {
                    "real": r,
                    "prompt": p,
                    "candidate": u,
                    "positive": win,
                    "n": win + lose,
                    "gen": g,
                    "models": {},
                }
            )
    return out


def fit(rows, desc):
    fold = np.array([r["prompt"] % 5 for r in rows])
    gen = np.array([r["gen"] for r in rows])
    for mode in ["first_frame", "first_quarter", "full"]:
        x = np.stack([desc[r["real"]][mode] - desc[r["candidate"]][mode] for r in rows])
        for f in np.unique(fold):
            beta = discriminant(x[fold != f])
            for i in np.flatnonzero(fold == f):
                rows[i]["models"][mode] = score(x[i] @ beta)
            if mode == "full":
                # Also exclude the test generator from training.
                for g in np.unique(gen[fold == f]):
                    beta = discriminant(x[(fold != f) & (gen != g)])
                    for i in np.flatnonzero((fold == f) & (gen == g)):
                        rows[i]["models"]["held_model"] = score(x[i] @ beta)


def estimate(c, edges):
    cases = json.loads(Path("cases.json").read_text())
    desc = features()
    pairs = pair_rows(c, edges, cases)
    fit(pairs, desc)
    out = {"all": screen(pairs)}
    answers = read_pairs()
    if answers:
        subset = []
        for row in pairs:
            pair = (row["real"], row["candidate"])
            if pair in answers:
                row["models"]["codex"] = answers[pair]
                subset.append(row)
        assert len(subset) == 59
        out["reader"] = screen(subset)
    return out


if __name__ == "__main__":
    c, recorded, edges = load()
    print(json.dumps(estimate(c, edges), indent=2))
