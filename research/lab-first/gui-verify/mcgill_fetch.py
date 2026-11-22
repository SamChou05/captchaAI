"""Recover external McGill functional and VLM judgments for doubly labeled items."""

import csv
import hashlib
import io
import json
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/b6d17e646009d6cb63d5dd7be78807b680693f61/"


def fetch(path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(root + path, timeout=45) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.75)


def main():
    rows = list(csv.DictReader(io.StringIO(fetch("data/annotations.csv").decode())))
    groups = defaultdict(list)
    for r in rows:
        groups[r["benchmark"], r["model_name"], r["task_id"]].append(r)
    pairs = [k for k, v in groups.items() if len(v) > 1]
    jobs = [
        (key, judge)
        for key in pairs
        for judge in ("claude-3.7-sonnet-noaxtree", "gpt-4o-noaxtree")
    ]

    def get(job):
        key, j = job
        bench, model, t = key
        f = "/".join(["judgments", bench, model, j, t + ".json"])
        b = fetch(f)
        d = json.loads(b)
        raw = d["trajectory_info"]["summary_info"]["cum_reward"]
        text = d["response"]["choices"][0]["message"]["content"]
        vals = re.findall(
            r"<success>\s*(successful|unsuccessful)\s*</success>", text, re.I
        )
        label = None if not vals else int(vals[-1].lower() == "successful")
        return key, j, raw, label, hashlib.sha256(b).hexdigest(), d["goal"]

    records = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, j, state, label, sha, goal in pool.map(get, jobs):
            if key not in records:
                records[key] = dict(
                    bench=key[0],
                    model=key[1],
                    task=key[2],
                    goal=goal,
                    state=state,
                    people=[
                        {
                            "worker": r["annotator_name"].strip(),
                            "outcome": r["trajectory_success"],
                        }
                        for r in groups[key]
                    ],
                    sha={},
                )
            assert records[key]["state"] == state
            records[key][j] = label
            records[key]["sha"][j] = sha
    with Path("raw/mcgill_dual.jsonl").open("w") as f:
        for v in records.values():
            f.write(json.dumps(v) + "\n")


if __name__ == "__main__":
    main()
