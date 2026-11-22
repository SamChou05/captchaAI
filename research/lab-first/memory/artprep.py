"""Recover independent short-catch and target outcomes for each artwork."""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

x = (
    pd.read_excel("art/Mastersheet_90.xlsx", header=2)
    .sort_values("Image")
    .reset_index(drop=True)
)
ids = x.Image.to_numpy(dtype=int)
assert len(ids) == 86 and 73 not in ids
ip = pd.read_csv("art/IP_39_withBayes.csv")
m = np.isclose(ip.OnlineMem.to_numpy()[:, None], x.CR) & np.isclose(
    ip["IP_HR"].to_numpy()[:, None], x["IP Score"]
)
assert np.all(m.sum(1) == 1) and np.all(m.sum(0) <= 1)
gallery = np.full(86, np.nan)
resmem = gallery.copy()
gallery[m.argmax(1)] = ip.IP_HR
resmem[m.argmax(1)] = ip.ResMem


def number(name):
    return int(re.search(r"\((\d+)\)", name)[1])


images = {}
for f in Path("art_scores").glob("*.npz"):
    pred = np.load(f)
    for name, sc, v in zip(pred["path"], pred["score"], pred["embedding"]):
        images[number(str(name))] = (sc, v.astype(float))
score = np.array([images[i][0] for i in ids])
v = np.array([images[i][1] for i in ids])
v /= np.linalg.norm(v, axis=1)[:, None]

p = pd.read_csv("art/Experiment_1_data_raw.csv")
p = p[p["Completion Status"].str.lower() == "completed"].drop_duplicates(
    subset="Internal ID"
)


def counts(strict):
    total = np.zeros((92, 22, 3), int)
    people = 0
    stats = Counter()
    for _, row in p.iterrows():
        seq = list(
            zip(
                row["Image Sequence"].split(","),
                row["Image Type"].split(","),
                row.Reponse.split(","),
            )
        )
        trials = [
            (number(n), int(t), r) for n, t, r in seq if t in ("1", "2", "3", "4")
        ]
        hits = sum(r == "11" for n, t, r in trials)
        missed = sum(t == 2 and r != "11" for n, t, r in trials)
        if not hits or (strict and missed >= 11):
            continue
        people += 1
        first = {}
        tested = set()
        for pos, (i, t, r) in enumerate(trials):
            if t in (1, 3):
                assert i not in first
                first[i] = (pos, r == "13")
            else:
                assert i not in tested
                tested.add(i)
                if i not in first:
                    assert t == 4
                    stats["reversed"] += 1
                    continue
                prior, fa = first[i]
                lag = pos - prior
                assert (1 <= lag <= 7 and t == 4) or (13 <= lag <= 19 and t == 2), (
                    lag,
                    t,
                )
                total[i, lag] += (1, r == "11", fa)
                stats[(t, r)] += 1
    print("participants", people, "counts", stats, flush=True)
    assert people == (119 if strict else 127)
    return total[ids]


n = counts(True)
inc = counts(False)
print("trials at each lag", n.sum(0)[:, 0].tolist())
np.savez_compressed(
    "artwork.npz",
    ids=ids,
    counts=n,
    inclusive=inc,
    gallery=gallery,
    percept=score,
    resmem=resmem,
    kernel=v @ v.T,
    contest=(x["Contest Selection"] == "Memorable").to_numpy(),
)
