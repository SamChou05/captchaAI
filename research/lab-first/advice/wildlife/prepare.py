"""Validate respondent-level alignment and export anonymized 80×198 response arrays."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def data():
    images = pq.read_table("deep.pd").to_pylist()
    idx = np.arange(len(images))
    np.random.default_rng(22077).shuffle(idx)
    images = [images[j] for j in idx]
    names = [r["image_name"] for r in images]
    if Path("keys.json").exists():
        assert names == json.loads(Path("keys.json").read_text())
    site = [k.split("/")[1] for k in names]
    order = sorted(
        set(site),
        key=lambda s: hashlib.sha256(("wild-advice-2822/" + s).encode()).digest(),
    )
    station = np.array([order.index(s) for s in site])
    gold = np.array([int(r["label"]) for r in images])
    hint = np.array([int(r["model_prediction"]) for r in images])
    score = np.array([float(r["model_score"]) for r in images])
    rows = pq.read_table("peeps.pd").to_pandas()
    keys = ["preds_msg", "defer_msg", "preds", "labels"]
    people = rows.pivot(
        index="participant_id", columns=keys, values="accuracy"
    ).sort_index(axis=1)
    counts = Counter(tuple(v) for v in np.rint(people.values * 5))
    observed = Counter()
    form = []
    partition = []
    answer = []
    condition = []
    code = {"NM": 0, "PO": 1, "DO": 2, "BM": 3}
    rng = np.random.default_rng(12259)
    for a in range(4):
        labels = np.array([r["human_ratings_form_" + str(a)] for r in images])
        z = np.array([code[r["condition_form_" + str(a)]] for r in images])
        cats = np.stack([z % 2, z // 2, hint, gold], axis=-1)
        correct = np.where(gold[:, None], labels > 3, labels < 3)
        hist = []
        for k in np.array(people.columns.tolist()):
            take = (cats == k).all(-1)
            assert take.sum() == 5
            hist.append(correct[take].sum(0))
        observed.update(tuple(v) for v in np.array(hist).T)
        n = labels.shape[1]
        form.extend([a] * n)
        partition.extend(rng.permutation(n) % 3)
        answer.append(labels)
        condition.append(z)
    assert observed == counts and len(observed) == 198
    return dict(
        station=station,
        gold=gold,
        hint=hint,
        score=score,
        form=np.array(form),
        partition=np.array(partition),
        answer=np.concatenate(answer, 1),
        condition=np.array(condition).T,
        source_row=idx,
    )


if __name__ == "__main__":
    np.savez_compressed("data.npz", **data())
