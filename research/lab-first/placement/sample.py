"""Choose target pairs reproducibly before model scoring."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations

from assets import ROOT, rows

# Shared categories supported by both placement checkpoints.
TYPES = {
    "book",
    "bottle",
    "cell phone",
    "chair",
    "cup",
    "keyboard",
    "laptop",
    "potted plant",
    "vase",
    "wine glass",
}
TEST_BG = {
    "7320",
    "30143",
    "34993",
    "43193",
    "54892",
    "58822",
    "62376",
    "64389",
    "69266",
    "73453",
    "78478",
    "90888",
    "142587",
    "162454",
    "191690",
    "193855",
    "210794",
    "218668",
    "259422",
    "266176",
    "271025",
    "315768",
    "318346",
    "328530",
    "329966",
    "346242",
    "349130",
    "356748",
    "379285",
    "414401",
    "418226",
    "436963",
    "460568",
    "461018",
    "463989",
    "477156",
    "482720",
    "490311",
    "502877",
    "502914",
    "512223",
}


def pick(*xs):
    return hashlib.sha256(
        ("|".join(["opaque-2026", *map(str, xs)])).encode()
    ).hexdigest()


def choices(split):
    # Restrict category and screen backgrounds for scene suitability. Group examples
    # with precisely matched scene, source object, width, height, and opposite decisions.
    by_obj = defaultdict(list)
    for r in rows(split):
        if r["cat"] in TYPES and (split == "train" or r["bg"] in TEST_BG):
            by_obj[r["cat"], r["fg"], r["bg"]].append(r)
    pairs = []
    statistics = Counter()
    for group, items in sorted(by_obj.items()):
        valid = [
            (a, b)
            for a, b in combinations(items, 2)
            if a["box"][2:] == b["box"][2:] and a["box"][:2] != b["box"][:2]
        ]
        if valid:
            a, b = min(valid, key=lambda z: pick(z[0]["id"], z[1]["id"]))
            statistics[f"{a['label'] + b['label']}_accepted_in_blind_pair"] += 1
        mixed = [(a, b) for a, b in valid if a["label"] != b["label"]]
        if mixed:
            a, b = min(mixed, key=lambda z: pick(z[0]["id"], z[1]["id"]))
            if pick("orientation", a["id"], b["id"])[-1] in "01234567":
                a, b = b, a
            pairs.append([a, b])
    return pairs, statistics


def save(split, selected):
    dest = ROOT / f"{split}.jsonl"
    dest.write_text("".join(json.dumps(z) + "\n" for z in selected))
    print(
        "selected",
        split,
        len(selected),
        "scenes",
        len({p[0]["bg"] for p in selected}),
        flush=True,
    )


def load(split):
    return [json.loads(s) for s in (ROOT / f"{split}.jsonl").read_text().splitlines()]


def test():
    selected, stats = choices("test")
    print(stats)
    save("test", selected)


# Integer positions in the ascending list of background IDs with a mixed pair.
TRAIN_INDEX = {
    0,
    1,
    2,
    3,
    6,
    7,
    8,
    9,
    10,
    13,
    14,
    15,
    17,
    18,
    20,
    21,
    23,
    24,
    26,
    27,
    28,
    29,
    32,
    33,
    34,
    36,
    37,
    38,
    39,
    40,
    43,
    44,
    45,
    47,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    57,
    58,
    61,
    62,
    63,
    64,
    65,
    66,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    80,
    81,
    84,
    85,
    86,
    88,
    89,
    90,
    91,
    92,
    94,
    95,
    96,
    97,
    98,
    99,
    100,
    101,
    102,
    105,
    106,
    108,
    110,
    111,
    112,
    113,
    114,
    116,
    117,
    118,
    119,
    120,
    122,
    123,
    124,
    125,
    127,
    128,
    129,
    130,
    132,
    134,
    135,
    136,
}


def unique(seq):
    picked = []
    used_fg = set()
    used_bg = set()
    for ps in sorted(seq, key=lambda zz: pick(*[r["id"] for r in zz])):
        r = ps[0]
        if r["fg"] in used_fg or r["bg"] in used_bg:
            continue
        picked.append(ps)
        used_fg.add(r["fg"])
        used_bg.add(r["bg"])
        if len(picked) == 64:
            break
    return picked


def train_selection():
    all_pairs, _ = choices("train")
    bgs = sorted({a["bg"] for a, b in all_pairs}, key=int)
    allowed = {bgs[j] for j in TRAIN_INDEX}
    candidates = [p for p in all_pairs if p[0]["bg"] in allowed]
    singles = [[r] for r in rows("train") if r["cat"] in TYPES and r["bg"] in allowed]
    return unique(candidates), unique(singles)


def train():
    paired, singles = train_selection()
    save("train", paired)
    save("singles", singles)


if __name__ == "__main__":
    if "train" in sys.argv:
        train()
    else:
        test()
