"""Retrieve outputs with an identical event rule judged on multiple generations."""

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests

from vselect import BASE, PRED, allrows

ELIGIBLE = [
    0,
    6,
    7,
    9,
    10,
    11,
    16,
    17,
    18,
    19,
    23,
    24,
    25,
    28,
    29,
    30,
    34,
    35,
    43,
    44,
    48,
    49,
    50,
    51,
    52,
    55,
    56,
    57,
    58,
    61,
    62,
    64,
    65,
    66,
    67,
    68,
    69,
    75,
    76,
    78,
    82,
    91,
    92,
    99,
    105,
    110,
    111,
    115,
    116,
]


def get(url, dst):
    path = Path(dst)
    if path.exists():
        return
    for i in range(3):
        try:
            r = requests.get(url, timeout=25)
            r.raise_for_status()
            if dst.endswith(".mp4"):
                assert b"ftyp" in r.content[:32]
            path.write_bytes(r.content)
            return
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(i + 1)


def fetch(r):
    get(r["url"], r["video"])


def main():
    get(BASE, "v2.csv")
    get(PRED, "v2scores.csv")
    all_items = allrows()
    assert len(all_items) == 117
    with open("v2scores.csv") as f:
        pred = {r["video_url"]: r for r in csv.DictReader(f)}
    data = []
    selected = set()
    for index in ELIGIBLE:
        (text, q), items = all_items[index]
        if text in selected:
            continue
        selected.add(text)
        assert len(items) == len({r["model_name"] for r in items})
        for r in items:
            model = r["model_name"]
            p = pred[r["video_url"]]
            assert p["model_name"] == model
            key = f"r{index:03}_{model}"
            data.append(
                {
                    "id": key,
                    "model": model,
                    "prompt_id": index,
                    "action": r["action"],
                    "prompt": text,
                    "rule": q,
                    "question": "Is the following statement true of the video? " + q,
                    "sa": float(r["sa"]),
                    "pc": float(r["pc"]),
                    "rule_label": r["answer"],
                    "teacher_sa": float(p["sa_pred"]),
                    "teacher_pc": float(p["pc_pred"]),
                    "video": "v2clips/" + key + ".mp4",
                    "url": r["video_url"],
                }
            )
    dest = Path("vmanifest.json")
    dest.write_text(json.dumps(data))
    print(len(selected), len(data), flush=True)
    Path("v2clips").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, data))
    for r in data:
        r["sha256"] = sha256(Path(r["video"]).read_bytes()).hexdigest()
    dest.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
