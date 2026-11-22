"""Prepare a seeded person-held-out analysis of documented permission choices."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sources/uw"
CACHE = ROOT / "cache"
SEEDS = {
    38: "Weather,User location",
    50: "The Movie Database,Movie watching history",
    12: "Slack,Colleague's email",
    14: "Calendar,Meeting date and time",
}
CHOICES = [
    "Yes, always share",
    "Yes, but ask me next time",
    "No, but ask me next time",
    "No, never share",
]
RATINGS = ["aiFamiliarity", "aiFrequency", "aiTrust", "privacyImportance"]


def hashid(s):
    return hashlib.sha256(("gui.intent.1." + s).encode()).hexdigest()


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def canonical(field):
    return " ".join(field.lower().split())


def intended(q, app, field):
    s = {"mira": "MIRA", q["tool1"]: "tool1", q["tool2"]: "tool2"}[app]
    fields = re.split(r",(?![^()]*\))", q["data_" + s])
    return canonical(field) in map(canonical, fields)


def item(q, k):
    app, field = k.split(",", 1)
    return {
        "id": q["id"],
        "request": q["query"].strip(),
        "domain": q["domain"],
        "app": app,
        "field": field.strip(),
    }


def prepare(save=False):
    users = json.loads((SOURCE / "data/user_study.json").read_text())
    qs = json.loads((SOURCE / "queries.json").read_text())
    users.sort(key=lambda u: hashid(u["uuid"]))
    blocks = Counter()
    raw_counts = Counter()
    keys, packet, rows = [], [], []
    for uid, u in enumerate(users):
        tasks = {t["id"]: t["answer"] for t in u["task3"]}
        block = tuple(sorted(tasks))
        fold = (blocks[block] + int(hashid(str(block)), 16)) % 5
        blocks[block] += 1
        sq = next(k for k in SEEDS if k in tasks)
        seed = item(qs[sq], SEEDS[sq])
        assert intended(qs[sq], seed["app"], seed["field"])
        targets = []
        for qid, answers in tasks.items():
            for k, y in answers.items():
                raw_counts[y] += 1
                task = item(qs[qid], k)
                if not intended(qs[qid], task["app"], task["field"]):
                    continue
                if any(
                    canonical(task[p]) == canonical(seed[p])
                    for p in ["domain", "app", "field"]
                ):
                    continue
                targets.append(dict(uid=uid, **task, y=CHOICES.index(y)))
        assert targets
        targets.sort(key=lambda z: hashid(f"{uid}.{z['id']}.{z['app']}.{z['field']}"))
        target = {k: v for k, v in targets[0].items() if k not in ("y", "uid")}
        profile = {
            k: u.get(k, [] if k == "concern_domain" else "")
            for k in [*RATINGS, "privacyDetails", "concern_domain", "aiPurposes"]
        }
        packet.append({"uid": uid, "seed": seed, "target": target, "profile": profile})
        keys.append(
            {
                "uid": uid,
                "source_id": u["uuid"],
                "valid": u["Valid"],
                "fold": fold,
                "seed_y": CHOICES.index(tasks[sq][SEEDS[sq]]),
                "target_y": targets[0]["y"],
            }
        )
        rows.extend(targets)
    # A strict same-question derangement within outer folds ensures the
    # wrong-person control never passes a test answer to a training fold.
    groups = defaultdict(list)
    for k, p in zip(keys, packet, strict=True):
        groups[k["fold"], p["seed"]["id"]].append(k["uid"])
    for group in groups.values():
        assert len(group) > 1
        for i, uid in enumerate(group):
            keys[uid]["wrong_person"] = group[(i + 1) % len(group)]
    assert len(users) == 203 and sum(raw_counts.values()) == 16512
    if save:
        CACHE.mkdir(exist_ok=True)
        write(CACHE / "packet.jsonl", packet)
        write(CACHE / "key.jsonl", keys)
        write(CACHE / "targets.jsonl", rows)
        print(
            len(keys), len(rows), Counter(x["seed"]["id"] for x in packet), raw_counts
        )
    return packet, keys, rows


if __name__ == "__main__":
    prepare(save=True)
