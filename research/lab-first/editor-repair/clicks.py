"""Select a recorded single-click donor and preserve the other 15 people's annotations."""

import csv
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def key(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def make():
    people = defaultdict(dict)
    with open("Defects.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            people[int(r["image_id"])][r["participant_id"]] = r
    ids = sorted(people[1], key=key)
    assert len(ids) == 23 and all(set(p) == set(ids) for p in people.values())
    donors, targets = ids[:8], ids[8:]
    with open("prompt.csv", encoding="utf-8-sig") as f:
        prompts = {
            int(r["image_id"].split(".")[0]): r["prompt"] for r in csv.DictReader(f)
        }

    def clicks(uid, i):
        loc = json.loads(people[uid][i]["Local Defects"] or "[]")
        return [[v["px"], v["py"]] for v in loc]

    total = 0
    positives = 0
    cases = []
    for uid, p in prompts.items():
        if not (301 <= uid <= 360 or 391 <= uid <= 450 or 501 <= uid <= 550):
            continue
        if re.search(
            r"\b(person|people|man|woman|men|women|hand|hands|worker|workers|gun|weapon|sword|war|military|religious|child|boy|girl|injury|blood|weaponry)\b",
            p,
            re.IGNORECASE,
        ):
            continue
        eligible = [
            i
            for i in donors
            if len(clicks(uid, i)) == 1
            and not json.loads(people[uid][i]["Global Defects"] or "[]")
        ]
        total += 1
        positives += len(eligible)
        if not eligible:
            continue
        donor = min(eligible, key=lambda i: key(f"{uid}-{i}"))
        cases.append(
            {
                "id": str(uid),
                "human": clicks(uid, donor)[0],
                "targets": [clicks(uid, i) for i in targets],
            }
        )
    print(
        "pool",
        total,
        "donors",
        total * 8,
        "singletons",
        positives,
        "eligible_images",
        len(cases),
    )
    cases.sort(key=lambda x: key(x["id"]))
    return cases[:64]


BASE = "https://raw.githubusercontent.com/Future-IQA/CO-AID/9b172542adc3aa9bab65562af1d00cafe4e5c1a2/CO-AID"


def get(which):
    src, dst = which
    path = Path(dst)
    if path.exists():
        return
    tmp = path.with_suffix(".download")
    with urllib.request.urlopen(BASE + "/" + src, timeout=90) as f:
        tmp.write_bytes(f.read())
    tmp.replace(path)


def images(cases):
    Path("coimages").mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as ex:
        list(
            ex.map(
                get,
                [
                    (
                        "AI-generated%20images/" + r["id"] + ".png",
                        "coimages/" + r["id"] + ".png",
                    )
                    for r in cases
                ],
            )
        )


if __name__ == "__main__":
    for path in ("Defects.csv", "prompt.csv"):
        get((path, path))
    # Exclude three repeated image IDs and three content-screened cases.
    skip = {"335", "343", "346", "394", "396", "436"}
    cases = [r for r in make() if r["id"] not in skip]
    assert len(cases) == 58
    Path("clicks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in cases))
    images(cases)
