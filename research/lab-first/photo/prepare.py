"""Build anonymized, chronological records and group near-duplicate source scenes."""

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def hashkey(v):
    return hashlib.sha256(("PPSD/linked/751/" + str(v)).encode()).hexdigest()


def scene_groups(ids, thumbnails):
    scenes = np.array([v.rsplit("_", 1)[0] for v in ids])
    unique = list(sorted(set(scenes)))
    parent = {s: s for s in unique}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)

    # Conservative group for the same toy captured in different scenes.
    for s in unique:
        if s.startswith("E6-"):
            union(s, "E6-00001")
    # Join any source scenes with at least one nearly identical luminance layout.
    for start in range(0, len(ids), 256):
        a, b = np.where(thumbnails[start : start + 256] @ thumbnails.T >= 0.985)
        for x, y in zip(a + start, b):
            if x < y and scenes[x] != scenes[y]:
                union(scenes[x], scenes[y])
    assert all(
        find(s) == find(s.replace("D2-", "D1-")) for s in unique if s.startswith("D2-")
    )
    return {s: find(s) for s in unique}


def read():
    with open("responses.zip", "rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "986fc5ed5bd3f1011d86cced61eade3a8f9f2f756c5c97be40a6a69f4a45bc1b"
        )
    with ZipFile("responses.zip") as z:
        load = lambda n: list(
            map(json.loads, z.read("responses/raw/" + n + ".jsonl").splitlines())
        )
        users = {r.get("user_id"): r for r in load("participants")}
        votes = defaultdict(list)
        for r in load("votes_items"):
            votes[r["user_id"]].append(r)
    good = [
        (k, sorted(v, key=lambda q: q["created_at"]))
        for k, v in votes.items()
        if len(v) == 80 and users.get(k, {}).get("finish_flag")
    ]
    return [
        (r, users[k].get("consistency"), users[k].get("display_type"))
        for k, r in sorted(good, key=lambda v: hashkey(v[0]))
    ]


def prepare():
    f = np.load("cache/descriptors.npz")
    groups = scene_groups(f["ids"], f["groups"])
    users = read()
    seen_scenes = sorted(set(groups.values()))
    keys = {}
    ids = {v: i for i, v in enumerate(f["ids"])}
    vlist = []
    stylefeat = []
    targets = []
    left = []
    consistency = []
    mobile = []
    gaps = []
    unknown = Counter()
    for votes, c, dev in users:
        times = [datetime.fromisoformat(x["created_at"]).timestamp() for x in votes]
        gap = np.diff(times)
        assert gap.min() > 0
        sequence = []
        target = []
        side = []
        consistency.append(float(c or 0))
        mobile.append(dev == "mobile")
        gaps.append(gap)
        for r in votes:
            a, b = r["left_style"], r["right_style"]
            assert a != b and r["phase"] == 1
            lo, hi = sorted((a, b))
            s = r["scene_id"]
            style = (s, lo, hi)
            key1 = f"{s}_{lo}"
            key2 = f"{s}_{hi}"
            if key1 not in ids or key2 not in ids:
                unknown[s[:2]] += 1
                sequence.append(-1)
            else:
                if style not in keys:
                    keys[style] = len(keys)
                    stylefeat.append(
                        [
                            ids[key1],
                            ids[key2],
                            seen_scenes.index(groups[s]),
                            int(s[1]),
                            ord(s[0]) - 65,
                            lo,
                            hi,
                        ]
                    )
                sequence.append(keys[style])
            choose = r["choice"]
            assert choose in ("left", "right", "skip")
            target.append(
                -1 if choose == "skip" else int((choose == "left") == (a == hi))
            )
            side.append(a == hi)
        vlist.append(sequence)
        targets.append(target)
        left.append(side)
    fields = dict(
        pair=np.array(vlist, dtype=int),
        table=np.array(stylefeat, dtype=int),
        label=np.array(targets, dtype=int),
        hi_left=np.array(left),
        consistency=np.array(consistency),
        mobile=np.array(mobile),
        gap=np.array(gaps),
    )
    np.savez_compressed("cache/session.npz", **fields)
    vis = np.stack(
        [np.fromfile("cache/vision/" + n + ".f32", dtype=np.float32) for n in f["ids"]]
    )
    np.save("cache/vision.npy", vis)
    Path("cache/scene_group.json").write_text(json.dumps(groups))
    print(
        len(users),
        "sessions;",
        len(keys),
        "observed pairs;",
        len(groups),
        "source ids;",
        len(set(groups.values())),
        "grouped;",
        unknown,
    )


def users_in_fold(d, fold, total):
    people = np.arange(len(d["pair"]))
    role = (people % total - fold) % total
    return (
        people[(role > 0) & (role < total // 2)],
        people[role >= total // 2],
        people[role == 0],
    )


def subset(d, fold, total):
    history, supplier, test = users_in_fold(d, fold, total)
    pair = d["pair"]
    label = d["label"]
    tab = d["table"]
    scene = tab[:, 2]
    refs = pair[test, :4]
    held = np.unique(scene[refs[refs >= 0]])
    istrain = ~np.isin(scene, held)
    s = pair[supplier, :2]
    good = np.all((s >= 0) & (label[supplier, :2] >= 0) & istrain[s], axis=1)
    good &= scene[s[:, 0]] != scene[s[:, 1]]
    supplies = supplier[good]
    return history, supplies, test, istrain


if __name__ == "__main__":
    prepare()
    d = np.load("cache/session.npz")
    for total in (10, 12):
        print(total, [len(subset(d, i, total)[1]) for i in range(total)])
