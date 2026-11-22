"""Package scores and anonymized native choices for offline replay."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def norm(s):
    return re.sub("[^a-z]", "", s.lower())


def read(name):
    items = [json.loads(l) for l in Path(name + ".jsonl").read_text().splitlines()]
    mapping = {x["clip"]: x for x in items}
    assert len(mapping) == len(items) == 1440
    return mapping


def cer(ref, hyp):
    a = norm(ref)
    b = norm(hyp)
    row = list(range(len(a) + 1))
    for c in b:
        cur = [row[0] + 1]
        for i, d in enumerate(a):
            cur.append(min(row[i] + (c != d), cur[-1] + 1, row[i + 1] + 1))
        row = cur
    return row[-1] / len(a)


ws = read("whistress")
ec = read("emphaclass")
prosody = read("prosody")
nwu = read("nwu")
with Path("evoc.csv").open() as f:
    rows = list(csv.DictReader(f))
workers = sorted({r["Annotator ID"] for r in rows})
assert len(workers) == 27 and len(rows) == 10811
by = defaultdict(list)
types = defaultdict(set)
raw_hit = defaultdict(list)
for row in rows:
    k = row["audio_path"].removeprefix("data/task3_emphasis/")
    by[k].append(row)
    types[workers.index(row["Annotator ID"])].add(row["Template"] + row["Sample"])
    raw_hit[row["Model"]].append(
        row["Annotation"].lower() == row["Ground Truth"].lower()
    )
assert set(ws) == set(ec) == set(by) == set(prosody)
# Store every individual raw response as an integer code with anonymous ID.
# 0–5 lexical positions, 6 unclear, 7 no word, 8 blank.
data = defaultdict(list)
for i, k in enumerate(sorted(by)):
    r = by[k][0]
    sentence = r["Sentence"]
    words = list(map(norm, sentence.split()))
    assert len(words) == len(set(words)) == 6
    target = norm(r["Ground Truth"])
    model, sample, template, _, context, filename = k.split("/")
    assert target == norm(filename.removesuffix(".wav"))
    vals = {
        "clip": k,
        "sentence": sentence,
        "context": context,
        "model": model,
        "sample": sample,
        "template": template,
        "requested": target,
        "intended": words.index(target) if target in words else -1,
        "seconds": ws[k]["seconds"],
        "nwu": nwu[k]["values"],
        "whi": ws[k]["scores"],
        "empha": ec[k]["words"],
        "pitch": prosody[k]["values"],
        "cer": cer(sentence, ec[k]["transcript"]),
        "aligned": ec[k]["ctc_score"] is not None,
    }
    for key, v in vals.items():
        data[key].append(v)
    for r in by[k]:
        assert sentence == r["Sentence"]
        label = norm(r["Annotation"])
        code = {"unclear": 6, "nowordemphasized": 7, "": 8}.get(label)
        if code is None:
            code = words.index(label)
        data["responses"].append([i, workers.index(r["Annotator ID"]), code])
data["cohort"] = [",".join(sorted(types[i])) for i in range(len(workers))]
np.savez_compressed("records.npz", **{k: np.array(v) for k, v in data.items()})
print("raw hit", {k: np.mean(v) for k, v in raw_hit.items()})
