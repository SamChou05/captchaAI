"""Sample household pairs with categories held out by concept."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONCEPTS = ["mass", "fragility", "deformability"]
EXCLUDE = {
    "kitchen knife",
    "knife",
    "hammer",
    "scissors",
    "screwdriver",
    "wrench",
    "baseball bat",
    "pressure cooker",
    "gas stove",
    "torch",
    "fireplace",
    "oven",
    "beetle",
    "cat",
    "dog",
    "duck",
    "owl",
    "mouse",
    "motorcycle",
}
OPTIONS = ["left", "right", "equal", "unclear"]


def metadata():
    byid = {}
    for split in ["train", "test"]:
        content = json.loads(Path(f"ego_objects_challenge_{split}.json").read_text())
        tags = {r["id"]: r["name"] for r in content["categories"]}
        frames = {r["id"]: r for r in content["images"]}
        for r in content["annotations"]:
            img = frames[r["image_id"]]
            # The challenge validation withheld categories: every category_id is 2.
            category = (
                img["main_category"] if split == "test" else tags[r["category_id"]]
            )
            byid[r["id"]] = {
                "file": Path(img["url"]).name,
                "box": r["bbox"],
                "cat": category,
                "instance": r["instance_id"],
                "size": [img["width"], img["height"]],
            }
    return byid


def subset(concept, split, info):
    path = Path("physobjects/annotations/crowdsourced") / concept / (split + ".csv")
    grouped = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            pair = tuple(int(r["annotation_id_" + str(i)]) for i in range(2))
            grouped[pair].append(OPTIONS.index(r["response"]))
    assert all(len(v) == 3 for v in grouped.values())
    allowed = {
        p: v
        for p, v in grouped.items()
        if not any(info[k]["cat"].lower() in EXCLUDE for k in p)
    }
    return allowed


def build_one(concept, info, rng):
    test = subset(concept, "test", info)
    train = subset(concept, "train", info)
    blocked = {
        k: {info[i][k] for pair in test for i in pair}
        for k in ["instance", "cat", "file"]
    }
    pool = [
        p
        for p in sorted(train)
        if all(info[i][k] not in keys for k, keys in blocked.items() for i in p)
    ]

    def same(p):
        return info[p[0]]["cat"] == info[p[1]]["cat"]

    within = [p for p in pool if same(p)]
    cross = [p for p in pool if not same(p)]
    first = min(len(within), 13)
    picked = []
    for source, n in [(within, first), (cross, 64 - first)]:
        picked.extend(source[k] for k in rng.choice(len(source), n, replace=False))
    cases = []
    for seq in [("test", test, list(test)), ("train", train, picked)]:
        split, judgments, indices = seq
        for pair in indices:
            order = rng.choice([-1, 1])
            keys = pair[::order]
            labels = [(1 - x if x < 2 and order == -1 else x) for x in judgments[pair]]
            cases.append(
                {
                    "concept": concept,
                    "split": split,
                    "labels": labels,
                    "ids": keys,
                    "same": same(pair),
                }
            )
    return cases, {
        "test": len(test),
        "train": 64,
        "pool": len(pool),
        "within_test": sum(map(same, test)),
        "within_train": first,
        "test_categories": len(blocked["cat"]),
        "test_instances": len(blocked["instance"]),
    }


if __name__ == "__main__":
    info = metadata()
    rng = np.random.default_rng(146812)
    allcases = []
    stats = {}
    for c in CONCEPTS:
        cases, stats[c] = build_one(c, info, rng)
        rng.shuffle(cases)
        allcases.extend(cases)
    for i, r in enumerate(allcases):
        r["case"] = i + 1
    Path("labels.json").write_text(json.dumps(allcases))
    ids = sorted({k for r in allcases for k in r["ids"]})
    Path("images.json").write_text(json.dumps({k: info[k] for k in ids}))
    Path("wanted.json").write_text(json.dumps(sorted({info[k]["file"] for k in ids})))
    print(json.dumps(stats, indent=2))
