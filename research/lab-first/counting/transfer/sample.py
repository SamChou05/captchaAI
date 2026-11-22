"""Choose prompts before reading any perceptual outcomes. Build blind and scoring records."""

import collections
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def key(*fields):
    return hashlib.sha256(
        "|".join(["geckonum-nov21-count-v1", *map(str, fields)]).encode()
    ).hexdigest()


root = Path("geckonum")
prompts = {r["dataset_id"]: r for r in csv.DictReader((root / "prompts.csv").open())}
types = {
    "numeric_simple": (0, 80, 8),
    "attribute-color": (1, 24, 4),
    "2-additive-color": (1, 24, 4),
}
colored = {
    x["entities"].split(":")[0].split(" ", 1)[1]
    for x in prompts.values()
    if x["prompt_type"] == "attribute-color"
}
nouns = {
    x["entities"].split(":")[0]
    for x in prompts.values()
    if x["prompt_type"] == "numeric_simple"
}
assert len(colored) == 5 and len(nouns) == 40
# Balance the five color nouns and the 35 other nouns separately.
train = set(sorted(colored, key=key)[:2] + sorted(nouns - colored, key=key)[:18])
selected = {}
for split, model in [("train", "imagen_d"), ("test", "muse_b")]:
    table = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader((root / f"annotations/task_1_{model}.csv").open()):
        idx = r["image_id"].rsplit("_", 1)[0]
        typ = prompts[idx]["prompt_type"]
        if typ in types and int(r["question_id"]) == types[typ][0]:
            table[idx][r["image_id"]].append(r)
    for typ, (qid, want, maxnum) in types.items():
        bycount = defaultdict(list)
        info = {}
        for idx, items in table.items():
            prompt = prompts[idx]
            if prompt["prompt_type"] != typ:
                continue
            term = prompt["entities"].split(",")[0].strip()
            entity, num = term.split(":")
            noun = entity.split(" ", 1)[1] if "color" in typ else entity
            target = int(num)
            if (noun in train) != (split == "train") or target > maxnum:
                continue
            if len(items) != 5 or any(
                len(rs) != 5 or len({r["annot_id"] for r in rs}) != 5
                for rs in items.values()
            ):
                continue
            bycount[target].append(idx)
            info[idx] = (noun, entity, target)
        ordered = [
            sorted(bycount[n], key=key, reverse=True) for n in range(1, maxnum + 1)
        ]
        assert sum(map(len, ordered)) >= want, (typ, split, list(map(len, ordered)))
        chosen = []
        while len(chosen) < want:
            for bucket in ordered:
                if bucket and len(chosen) < want:
                    chosen.append(bucket.pop())
        for idx in chosen:
            noun, entity, target = info[idx]
            for image, rs in table[idx].items():
                questions = {r["question"] for r in rs}
                assert len(questions) == 1
                question = rs[0]["question"]
                code = key(model, image, qid)[:16]
                selected[code] = {
                    "id": code,
                    "split": split,
                    "image_path": "images/" + code + ".png",
                    "question": question,
                    "entity": entity,
                    "noun": noun,
                    "target": target,
                    "prompt_type": typ,
                    "prompt": prompts[idx]["prompt"],
                    "model": model,
                    "dataset_id": idx,
                    "image_id": image,
                    "question_id": qid,
                    "annot_ids": [r["annot_id"] for r in rs],
                    "raw_answers": [r["raw_answer"] for r in rs],
                    "answers": [float(r["answer"]) for r in rs],
                }
assert len(selected) == 1280
# Four Imagen-D image IDs have rater records but are absent in the public bucket inventory.
missing = {
    "geckonum_00457_1",
    "geckonum_00517_0",
    "geckonum_00557_1",
    "geckonum_00457_0",
}
selected = {
    k: r
    for k, r in selected.items()
    if r["split"] != "train" or r["image_id"] not in missing
}
assert len(selected) == 1276
fields = ["id", "split", "image_path", "question", "entity"]
with open("labels.jsonl", "w") as labels, open("manifest.jsonl", "w") as out:
    for code in sorted(selected):
        r = selected[code]
        print(json.dumps(r), file=labels)
        print(json.dumps({k: r[k] for k in fields}), file=out)
for split in ("train", "test"):
    rows = [r for r in selected.values() if r["split"] == split]
    print(
        split,
        len(rows),
        len({x["noun"] for x in rows}),
        collections.Counter(r["prompt_type"] for r in rows),
    )
