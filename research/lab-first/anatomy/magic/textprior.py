"""Exploratory existing-label control using generation prompts alone."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from fetch import TRAIN_SUM, labels, norm

TAG = "L3: Hand Structure Deformity"


def main():
    rows = json.loads(Path("cohort.json").read_text())
    test = {r["images"]: norm(r) for r in map(json.loads, open(".work/test.jsonl"))}
    held = [test[r["name"]] for r in rows]
    excluded = set(held)
    counts = Counter()
    positive = Counter()
    for row in map(json.loads, labels("train", TRAIN_SUM).open()):
        prompt = norm(row)
        if prompt not in excluded:
            counts[prompt] += 1
            positive[prompt] += int(TAG in json.dumps(row["response"]))
    print(
        f"{sum(counts.values())} training rows, {len(counts)} unique prompts",
        flush=True,
    )
    # English word or individual character, with adjacent bigrams for Chinese text.
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)[a-z0-9_]+|[^\W\d_]",
        ngram_range=(1, 2),
        min_df=5,
        max_features=50000,
        sublinear_tf=True,
    )
    x = vectorizer.fit_transform(counts)
    targets = [positive[p] / n for p, n in counts.items()]
    # Repeated text has an identical feature vector, so weighting prompt means
    # by occurrence count gives the same ridge minimizer as fitting every row.
    model = Ridge(alpha=10, solver="lsqr", tol=1e-5)
    model.fit(x, targets, sample_weight=np.array(list(counts.values())))
    scores = model.predict(vectorizer.transform(held))
    with open("prior.jsonl", "w") as f:
        for r, p in zip(rows, scores, strict=True):
            f.write(json.dumps(dict(file=r["file"], score=p)) + "\n")


if __name__ == "__main__":
    main()
