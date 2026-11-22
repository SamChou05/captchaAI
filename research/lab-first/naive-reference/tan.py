"""Only first exposure to each target. Merge identical descriptions on the same target."""

import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from source import S, h, read, unpack, write


def messages():
    data = {}
    for file in ["tgmatcheryoked-trials", "tgmatcher5"]:
        seen = defaultdict(set)
        read_time = {}
        for r in read(file):
            person = r["workerid"]
            # Exclude identifiers the data reuses for multiple sessions, plus
            # source's incomplete sessions. Omitting all duplicates is conservative.
            if person in ("3157", "3202", "4969", "5003", "141", "35", "4957"):
                continue
            trial = (int(r["trial_index"]) - 3) // 3 + 1
            if r["type"] == "reading":
                read_time[person, trial] = sum(unpack(r["rt"]))
            if r["type"] != "selection":
                continue
            t = r["correct_tangram"]
            if t in seen[person]:
                continue
            seen[person].add(t)
            v = unpack(r["text"])
            if len(v) != 1 or not v[0].get("text") or len(v[0]["text"].split()) > 8:
                continue
            if r["selected"] not in list(S):
                continue
            text = v[0]["text"]
            key = h(text + "/" + t)[:12]
            item = data.setdefault(
                key, dict(id=key, text=text, target=t, votes=[], games=[])
            )
            if r["gameId"] not in item["games"]:
                item["games"].append(r["gameId"])
            item["votes"].append(
                dict(
                    person=person,
                    order=trial,
                    first=True,
                    response=r["selected"],
                    rt=int(r["button_rt"]) + read_time[person, trial],
                )
            )
    return {k: v for k, v in data.items() if len(v["votes"]) >= 6}


def models(selected):
    preds = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob("sources/*/no_context*logprobs.csv")):
        for r in csv.DictReader(open(path)):
            v = unpack(r["message"])
            if len(v) != 1 or not v[0].get("text"):
                continue
            key = h(v[0]["text"] + "/" + r["target"])[:12]
            vals = unpack(r["model_logprobs"])
            if key not in selected or not vals:
                continue
            probs = np.array([math.exp(vals[k]) if k in vals else 0.0 for k in S])
            if probs.sum() > 0:
                preds[key][Path(path).name].append(probs / probs.sum())
    return {
        k: {name: np.mean(ls, axis=0).tolist() for name, ls in v.items()}
        for k, v in preds.items()
    }


def main():
    items = messages()
    pred = models(items)
    rs = sorted(
        [x for x in items.values() if len(pred.get(x["id"], {})) == 8],
        key=lambda r: r["id"],
    )
    for r in rs:
        assert len(r["votes"]) == len(set(v["person"] for v in r["votes"]))
        r["model"] = pred[r["id"]]
    write("tan.jsonl", rs)
    write("tan_packet.jsonl", [dict(id=r["id"], text=r["text"]) for r in rs])
    print(len(items), len(rs))


if __name__ == "__main__":
    main()
