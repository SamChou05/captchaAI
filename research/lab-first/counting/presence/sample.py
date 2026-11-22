"""Freeze matched zero and positive keys using two rather than all five raters."""

import collections
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(
    os.getenv("PRESENCE_CACHE", "/private/tmp/lab-first/count-presence")
).resolve()
HERE = Path(__file__).resolve().parent
REV = "c28e751a11f8b0b5f7f84433cce114749f63df9f"
BASE = (
    f"https://raw.githubusercontent.com/google-deepmind/geckonum_benchmark_t2i/{REV}/"
)
BUCKET = "https://storage.googleapis.com/geckonum_t2i_benchmark/"


def h(*t):
    return hashlib.sha256(
        "|".join(["dalle-presence-20261121", *map(str, t)]).encode()
    ).hexdigest()


SOURCE_SHA = {
    "prompts.csv": "6cc35c04becc210c75c91f4a783eb0f7b98292f190e1b95131dd501a19d205f1",
    "annotations/task_1_dalle_3.csv": "141f3e147b5bf459f9f5121c849c9ae99c42203a18b60e27e3e3f69cff5f6e22",
    "annotations/task_1_imagen_c.csv": "dcad250884df86859ed4b8112d91123b21d953db9aaaa1d2c962932d5c7df36e",
}
MANIFEST_SHA = {
    "dalle_3": "66ba5cf8a7acfe176689782504b2a77e0e1a587a58fc715dd6f67bbd0894b4e0",
    "imagen_c": "df2104dc83efb71b6dec3b60b78073d45019b9d38fca6f1db8ffafcb1b089738",
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def source(name):
    p = ROOT / "sources" / name
    if not p.exists() or sha(p.read_bytes()) != SOURCE_SHA[name]:
        with urlopen(BASE + name, timeout=90) as r:
            content = r.read()
        assert sha(content) == SOURCE_SHA[name]
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(content)
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def inventory(model):
    import xml.etree.ElementTree as ET
    from urllib.parse import urlencode

    path = ROOT / f"{model}.json"
    if path.exists():
        return json.loads(path.read_text())
    result = {}
    marker = ""
    while True:
        query = urlencode({"prefix": model + "/", "marker": marker, "max-keys": 1000})
        with urlopen(BUCKET + "?" + query, timeout=60) as r:
            root = ET.fromstring(r.read())
        for obj in root.findall("{*}Contents"):
            key = obj.find("{*}Key").text
            md5 = obj.find("{*}ETag").text.strip('"')
            result[Path(key).stem] = [key, md5, int(obj.find("{*}Size").text)]
        if root.find("{*}IsTruncated").text != "true":
            break
        marker = root.find("{*}NextMarker").text
    ROOT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return result


def pool(model):
    image = inventory(model)
    meta = {r["dataset_id"]: r for r in source("prompts.csv")}
    legacy = set((HERE / "earlier.txt").read_text().splitlines())
    seen = {meta[i]["prompt"] for i in legacy}
    table = defaultdict(list)
    for r in source(f"annotations/task_1_{model}.csv"):
        table[(r["image_id"], r["question_id"])].append(r)
    records = []
    for (id, q), rows in table.items():
        idx = id.rsplit("_", 1)[0]
        m = meta[idx]
        kind = m["prompt_type"]
        question = rows[0]["question"]
        if (
            m["prompt"] in seen
            or id not in image
            or not question.endswith(" are in the image?")
        ):
            continue
        if len(rows) != 5 or len({r["annot_id"] for r in rows}) != 5:
            continue
        assert len({r["question"] for r in rows}) == 1
        rows.sort(key=lambda r: h("raters", id, q, r["annot_id"]))
        a, b = [min(9, float(v["answer"])) for v in rows[:2]]
        key = int(a) if a == b and a % 1 == 0 else None
        noun = question[len("How many ") : -len(" are in the image?")]
        color = bool(re.match("^(black|red|green|white|blue|yellow) ", noun))
        if color:
            noun = noun.split(" ", 1)[1]
        group = (
            "color"
            if color
            else "single"
            if kind in ("numeric_simple", "numeric_sentence", "attribute-color")
            else "multi"
        )
        code = h(model, id, q)[:18]
        path, md5, size = image[id]
        records.append(
            {
                "model": model,
                "id": code,
                "index": idx,
                "image": id,
                "qid": q,
                "question": question,
                "noun": noun,
                "group": group,
                "kind": kind,
                "key": key,
                "matching": None,
                "anchor_counts": [a, b],
                "raw": rows[2:],
                "path": path,
                "md5": md5,
                "size": size,
            }
        )
    return records


def frozen(candidates, exclude=(), maxpairs=None, allzero=True):
    table = defaultdict(lambda: [[], []])
    stats = defaultdict(collections.Counter)
    for row in candidates:
        s = stats[row["group"]]
        s["total"] += 1
        # Aggregate the ten possible key pairs as a descriptive check only.
        counts = row["anchor_counts"] + [min(9, float(v["answer"])) for v in row["raw"]]
        z = counts.count(0)
        s["zero_clicks"] += z
        s["all_pair_zero"] += z * (z - 1) // 2
        k = row["key"]
        if k is None:
            continue
        s["keyed_0_9"] += 1
        if k == 9:
            continue
        s["keyed_0_8"] += 1
        if k == 0:
            s["zero"] += 1
        if row["index"] not in exclude:
            table[row["index"], row["qid"]][int(k > 0)].append(row)
    matched = {}
    for name, (neg, pos) in sorted(table.items(), key=lambda x: h("pair", *x[0])):
        if not neg or not pos or name[0] in matched:
            continue
        a = min(neg, key=lambda r: h("neg", r["id"]))
        b = min(pos, key=lambda r: h("pos", r["id"]))
        assert (
            a["question"] == b["question"]
            and a["index"] == b["index"]
            and a["md5"] != b["md5"]
        )
        matched[name[0]] = (a, b)
    if maxpairs:
        # Enrich the reserve for single-object failures corresponding to the first study.
        samples = [v for v in matched.values() if v[0]["group"] == "single"][
            : maxpairs // 2
        ]
        used = {v[0]["index"] for v in samples}
        samples += [v for v in matched.values() if v[0]["index"] not in used][
            : maxpairs - len(samples)
        ]
    else:
        samples = list(matched.values())
    natural = set()
    if allzero:
        natural = {v["id"] for v in candidates if v["key"] == 0}
        positives = [v for v in candidates if v["key"] is not None and 0 < v["key"] < 9]
        natural.update(
            v["id"]
            for v in sorted(positives, key=lambda r: h("population", r["id"]))[:160]
        )
    for a, b in samples:
        a["matching"] = b["matching"] = h("paired", a["model"], a["index"])[:16]
    chosen = []
    for v in candidates:
        v["natural"] = v["id"] in natural
        if v["natural"] or v["matching"]:
            chosen.append(v)
    stats = dict(stats)
    return chosen, stats


def write(model, candidates):
    exclusions = set()
    if model != "dalle_3":
        exclusions = {
            json.loads(v)["index"]
            for v in (ROOT / "dalle_3_labels.jsonl").read_text().splitlines()
        }
    chosen, stats = frozen(
        candidates,
        exclusions,
        maxpairs=48 if model != "dalle_3" else None,
        allzero=model == "dalle_3",
    )
    with (
        (ROOT / f"{model}_labels.jsonl").open("w") as labels,
        (ROOT / f"{model}_manifest.jsonl").open("w") as manifest,
    ):
        for v in sorted(chosen, key=lambda r: r["id"]):
            r = {k: v[k] for k in ["id", "question", "path", "md5", "size"]}
            print(json.dumps(r), file=manifest)
            val = {
                k: v[k]
                for k in [
                    "id",
                    "image",
                    "qid",
                    "index",
                    "matching",
                    "natural",
                    "key",
                    "noun",
                    "group",
                    "kind",
                ]
            }
            val["answers"] = [min(9, float(t["answer"])) for t in v["raw"]]
            val["worker"] = [h("worker", t["annot_id"])[:12] for t in v["raw"]]
            print(json.dumps(val), file=labels)
    (ROOT / f"{model}_pool.json").write_text(json.dumps(stats, indent=2))
    assert sha((ROOT / f"{model}_manifest.jsonl").read_bytes()) == MANIFEST_SHA[model]
    return chosen


def create():
    models = ["dalle_3", "imagen_c"]
    source_rows = {k: pool(k) for k in models}
    selected = {k: write(k, source_rows[k]) for k in models}
    assert not {r["index"] for r in selected["dalle_3"]} & {
        r["index"] for r in selected["imagen_c"]
    }
    # Equal weight to shared prompt/question groups regardless of seed count.
    fractions = {}
    for k, v in source_rows.items():
        d = defaultdict(list)
        for r in v:
            d[r["index"], r["qid"]].append(int(r["key"] == 0))
        fractions[k] = {name: sum(z) / len(z) for name, z in d.items()}
    common = set(fractions["dalle_3"]) & set(fractions["imagen_c"])
    return {
        "common_prompts_questions": len(common),
        "rate": {
            g: sum(d[id] for id in sorted(common)) / len(common)
            for g, d in fractions.items()
        },
    }


if __name__ == "__main__":
    print(create())
