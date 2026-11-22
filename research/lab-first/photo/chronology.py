"""Build chronological reference episodes from the 50 PrefLUT validation users."""

import json
from pathlib import Path
from zipfile import ZipFile

from mapping import read_all
from prepare import read


def create(episode):
    users = {r["dataset_user_id"]: r["user_id"] for r in episode}
    by = {rows[0]["user_id"]: rows for rows, c, dev in read()}
    with ZipFile("responses.zip") as z:
        names = sorted(
            n for n in z.namelist() if "/processed/" in n and n.endswith(".json")
        )
    alias = json.load(open("cache/aliases.json"))
    groups = json.load(open("cache/scene_group.json"))
    out = []
    for name, (uid, proc, vs) in zip(names, read_all(), strict=True):
        member = Path(name).stem.split("_")[0]
        if member not in users or uid not in by or uid in alias["donors"]:
            continue
        records = []
        seen = set()
        for idx, r in enumerate(by[uid]):
            s = r["scene_id"]
            a, b = r["left_style"], r["right_style"]
            if s in alias["mapping"]:
                s, i, j = alias["mapping"][s]
                a, b = [i, j][a], [i, j][b]
            g = groups[s]
            if r["choice"] == "skip" or g in seen:
                if idx < 3:
                    break
                continue
            seen.add(g)
            if r["choice"] == "right":
                a, b = b, a
            records.append(
                dict(
                    dataset_user_id=member,
                    user_id=users[member],
                    dataset_scene_id=s,
                    preferred_image=f"src/{s[:2]}/{s}_{a}.jpg",
                    non_preferred_image=f"src/{s[:2]}/{s}_{b}.jpg",
                    role="reference" if idx < 3 else "query",
                    index=idx + 1,
                )
            )
            if len(records) == 19:
                break
        if len(records) == 19:
            out += records
    return out
