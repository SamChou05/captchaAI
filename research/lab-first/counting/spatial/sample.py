"""Read the four original answers per generated image from GeckoNum spatial prompts."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("geckonum")


def read():
    prompts = {
        p["dataset_id"]: p
        for p in csv.DictReader((ROOT / "prompts.csv").open())
        if p["prompt_type"] == "attribute-spatial"
    }
    for file in sorted((ROOT / "annotations").glob("task_1_*.csv")):
        byimg = defaultdict(lambda: defaultdict(list))
        model = file.stem[7:]
        for row in csv.DictReader(file.open()):
            pid = row["image_id"].rsplit("_", 1)[0]
            if pid in prompts:
                byimg[row["image_id"]][int(row["question_id"])].append(row)
        for img, qs in sorted(byimg.items()):
            if set(qs) != {0, 1, 2, 3} or any(
                len(v) != 5 or len({r["annot_id"] for r in v}) != 5 for v in qs.values()
            ):
                continue
            prompt = prompts[img.rsplit("_", 1)[0]]
            entities = [s.strip().split(":") for s in prompt["entities"].split(",")]
            for i in range(2):
                ordered = [qs[i], qs[1 - i], qs[i + 2]]
                answers = [[float(v["answer"]) for v in group] for group in ordered]
                workers = [[v["annot_id"] for v in group] for group in ordered]
                modes = [Counter(v).most_common(1)[0] for v in answers[:2]]
                yield {
                    "model": model,
                    "image_id": img,
                    "dataset_id": prompt["dataset_id"],
                    "direction": i,
                    "noun": entities[i][0],
                    "anchor": entities[1 - i][0],
                    "target": int(entities[i][1]),
                    "questions": [s[0]["question"] for s in ordered],
                    "answers": answers,
                    "workers": workers,
                    "totals": modes,
                }


def key(*a):
    return hashlib.sha256(
        "|".join(["gecko-spatial-2026-v1", *map(str, a)]).encode()
    ).hexdigest()


def samples():
    rows = []
    for r in read():
        stamp = r["model"], r["image_id"]
        ids = sorted(r["workers"][0], key=lambda worker: key(*stamp, worker))
        assert all(set(w) == set(ids) for w in r["workers"])
        r["answers"] = [
            [a[w.index(i)] for i in ids] for a, w in zip(r["answers"], r["workers"])
        ]
        r["workers"] = ids
        x, y, _side = r["answers"]
        if (
            min(y[:3]) != 1
            or max(y[:3]) != 1
            or min(x[:3]) != max(x[:3])
            or not x[0].is_integer()
            or not 0 <= x[0] <= 3
        ):
            continue
        r["total"] = int(x[0])
        r["id"] = key(*stamp, r["direction"])[:16]
        rows.append(r)
    return rows


rows = [r for r in samples() if r["model"] != "dalle_3"]
positive = defaultdict(list)
negative = []
for r in rows:
    if r["total"]:
        positive[(r["model"], r["image_id"])].append(r)
    else:
        negative.append(r)
chosen = [
    min(rs, key=lambda r: key(r["id"], "orientation")) for rs in positive.values()
]
questions = {r["questions"][2] for r in chosen}
# Prioritize absences with a matching positive question; retain positive cases first.
negative.sort(
    key=lambda r: (r["questions"][2] not in questions, key(r["id"], "control"))
)
chosen += negative[: 256 - len(chosen)]
chosen.sort(key=lambda r: r["id"])
assert len(chosen) == len({(r["model"], r["image_id"]) for r in chosen}) == 256
with open("manifest.jsonl", "w") as m, open("labels.jsonl", "w") as f:
    for r in chosen:
        r["image_path"] = "images/" + r["id"] + ".png"
        question = r["questions"][2]
        terms = re.findall(r"\b(left|right|above|below)\b", question)
        assert len(terms) == 1, question
        r["side"] = terms[0]
        del r["totals"]
        print(json.dumps(r), file=f)
        print(
            json.dumps(
                {
                    k: r[k]
                    for k in ("id", "image_path", "noun", "anchor", "side", "questions")
                }
            ),
            file=m,
        )
print(len(chosen), Counter(r["total"] for r in chosen))
