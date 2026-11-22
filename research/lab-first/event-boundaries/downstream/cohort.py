"""Sample ordinary animal videos with two non-overlapping question-specific events."""

import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

animal = r"dog|pupp(?:y|ies)|cat|kitten|bird|duck|goose|geese|parrot|elephant|giraffe|horse|pony|rabbit|monkey|panda|bear|zebra|squirrel|sheep|turtle|goat|penguin|animal|fish|hamster|cow|seal|dolphin|chicken|lion|meerkat|hamster|ferret|hedgehog|pet|otter|seal"
exclude = r"baby|babies|toddler|child|children|kid|boy|girl|fight|attack|bite|biting|kill|hurt|injur|gun|shoot|knife|weapon|dead|death|blood|predator|prey|chase|hunting|naked|bath|pain|sex|kick|wrestl|abuse|hit|hitting|stab|battle|slap|punch|swimwear|bikini"


def hashkey(s):
    return hashlib.sha256(("event-pairs-v1:" + s).encode()).hexdigest()


def load(split, animals=True):
    meta = json.loads(Path("gsub_" + split + ".json").read_text())
    groups = defaultdict(list)
    with open(split + ".csv") as f:
        for r in csv.DictReader(f):
            spans = meta[r["video_id"]]["location"].get(r["qid"], [])
            choices = [r["a" + str(k)] for k in range(5)]
            if choices.count(r["answer"]) != 1:
                continue
            groups[r["video_id"]].append(
                {
                    "video": r["video_id"],
                    "id": r["video_id"] + "_" + r["qid"],
                    "q": r["question"],
                    "opts": choices,
                    "key": choices.index(r["answer"]),
                    "spans": spans,
                    "kind": r["type"],
                    "split": split,
                    "frames": int(r["frame_count"]),
                }
            )
    pairs = {}
    for vid, qs in groups.items():
        words = " ".join(a["q"] + " " + a["opts"][a["key"]] for a in qs)
        if animals and not re.search(r"\b(" + animal + r")s?\b", words, re.IGNORECASE):
            continue
        if re.search(r"\b(" + exclude + r")", words, re.IGNORECASE):
            continue
        duration = meta[vid]["duration"]
        if duration < 12:
            continue
        valid = [
            a
            for a in qs
            if len(a["spans"]) == 1
            and 0 <= a["spans"][0][0] < a["spans"][0][1] <= duration + 1
        ]
        candidates = [
            (a, b)
            for a, b in itertools.combinations(valid, 2)
            if a["spans"][0][1] <= b["spans"][0][0]
            or b["spans"][0][1] <= a["spans"][0][0]
        ]
        if candidates:
            pairs[vid] = min(
                candidates, key=lambda pair: hashkey("|".join(q["id"] for q in pair))
            )
    return pairs


if __name__ == "__main__":
    for s in ["val", "test"]:
        print(s, len(load(s)), len(load(s, False)))
