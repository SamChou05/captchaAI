"""Recover structural aliases of the fixed sets from public raw/processed record ordering."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


def read_all():
    votes = defaultdict(list)
    users = []
    with ZipFile("responses.zip") as z:
        for i in map(
            json.loads, z.read("responses/raw/votes_items.jsonl").splitlines()
        ):
            if i["choice"] == "skip":
                continue
            a, b = i["left_style"], i["right_style"]
            if i["choice"] == "right":
                a, b = b, a
            votes[i["user_id"]].append((i["scene_id"], a, b))
        sets = {k: set(v) for k, v in votes.items()}
        for n in sorted(z.namelist()):
            if "/processed/" not in n or not n.endswith(".json"):
                continue
            proc = [
                (k, int(i["prefer"]), int(i["non_prefer"]))
                for k, i in json.loads(z.read(n)).items()
            ]
            keys = set(proc)
            match = sorted(sets, key=lambda uid: -len(keys & sets[uid]))
            uid = match[0]
            assert len(keys & sets[uid]) >= 0.7 * len(proc) and len(
                keys & sets[match[1]]
            ) <= 0.6 * len(proc)
            users.append((uid, proc, votes[uid]))
    assert len({x[0] for x in users}) == 521
    return users


def main():
    users = read_all()
    complete = {}
    counts = Counter()
    donor = {}
    for uid, proc, vs in users:
        uniq = dict.fromkeys(s for s, _, _ in vs)
        f = [k for k in uniq if k.startswith("F")]
        if not f:
            continue
        subset = f[0][:2]
        if len(f) != 16 or len(uniq) != len(proc):
            continue
        if not all(a.startswith("F") or a == b[0] for a, b in zip(uniq, proc)):
            continue
        rows = {k: (a, b) for k, a, b in vs}
        m = {}
        for yr, yn in zip(uniq, proc):
            if yr.startswith("F"):
                i, j = rows[yr]
                scene, x, y = yn
                assert sorted([i, j]) == [0, 1]
                m[yr] = [scene, x if i == 0 else y, y if i == 0 else x]
        if subset not in complete:
            complete[subset] = m
            donor[subset] = uid
        assert complete[subset] == m
        counts[subset] += 1
    print("exact complete sources", counts)
    if not len(complete) == 2:
        return
    combined = {k: v for m in complete.values() for k, v in m.items()}
    counts = Counter()
    for uid, proc, vs in users:
        order = {}
        converted = set()
        for scene, i, j in vs:
            if scene in combined:
                name, a, b = combined[scene]
                scene, i, j = name, [a, b][i], [a, b][j]
            order[scene] = (i, j)
            converted.add((scene, i, j))
        fixed = any(s.startswith("F") for s, _, _ in vs)
        contains = set(proc) <= converted
        same = order == {s: (i, j) for s, i, j in proc}
        counts[fixed, contains, same] += 1
        assert contains
    Path("cache/aliases.json").write_text(
        json.dumps(dict(mapping=combined, donors=list(donor.values())), indent=2)
    )
    print(counts)


if __name__ == "__main__":
    main()
