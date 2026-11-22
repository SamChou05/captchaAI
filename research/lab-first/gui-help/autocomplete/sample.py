"""Select unrequested autocomplete offers by row number before looking at outcomes."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

DIGEST = "372b5c5b857a919a0833418ae12fab28f768c988a76a399e592d1c41d889dddc"
TUTORIAL = "sum_product"
WARMUP = "even_odd_count"
EXCLUDE = {"login_authenticator", "encode_message"}


def select(folder):
    path = Path(folder) / "auto.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    by_task = defaultdict(list)
    with path.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["task_name"] in EXCLUDE or row["requested"] != "False":
                continue
            row["idx"] = i
            row["timestamp"] = float(row["timestamp"])
            by_task[row["programmer_id"], row["task_name"]].append(row)
    for offers in by_task.values():
        offers.sort(key=lambda v: v["timestamp"])
        for ordinal, row in enumerate(offers):
            row["ordinal"] = ordinal
    first = {
        user: rows[0] for (user, task), rows in by_task.items() if task == TUTORIAL
    }
    warm = {user: rows for (user, task), rows in by_task.items() if task == WARMUP}
    targets = []
    for (user, task), rows in sorted(by_task.items()):
        if user not in first or user not in warm or task in {TUTORIAL, WARMUP}:
            continue
        before = [r for r in warm[user] if r["timestamp"] < rows[0]["timestamp"]]
        if not before or first[user]["timestamp"] >= rows[0]["timestamp"]:
            continue
        for row in rows:
            row["warm_n"] = len(before)
            row["warm_yes"] = sum(int(r["accepted"]) for r in before)
            targets.append(row)
    users = {r["programmer_id"] for r in targets}
    return {u: r for u, r in first.items() if u in users}, targets
