"""Check block, display variants, strict domain exclusions and one-time permissions."""

import json
import sys
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer

from analyze import ASK, NOW, compute, load, model_inputs, scores
from prepare import ROOT, SOURCE, intended


def block_info(rows, keys, packet):
    qs = json.loads((SOURCE / "queries.json").read_text())
    users = {
        u["uuid"]: u for u in json.loads((SOURCE / "data/user_study.json").read_text())
    }
    features = []
    for row in rows:
        i = row["uid"]
        u = users[keys[i]["source_id"]]
        tasks = {q["id"]: q["answer"] for q in u["task3"]}
        trained = {q["id"] for q in u["task1"]}
        seed = packet[i]["seed"]["id"]
        z = {"block": str(tuple(sorted(tasks)))}
        for name, qid in [("seed", seed), ("target", row["id"])]:
            z[name + "_distractors"] = int(
                any(not intended(qs[qid], *k.split(",", 1)) for k in tasks[qid])
            )
            z[name + "_tool_task"] = int(qid in trained)
        features.append(z)
    return DictVectorizer().fit_transform(features)


def analyze():
    rows, keys, packet, codex, qwen = load()
    inputs = model_inputs(rows, keys, packet, codex, qwen)
    uid = np.array([r["uid"] for r in rows])
    y = np.array([r["y"] for r in rows])
    seed = np.array([k["seed_y"] for k in keys])
    compare = [("real", "auto")]
    seed_domains = np.array([p["seed"]["domain"] for p in packet])[uid]
    added = block_info(rows, keys, packet)
    report = {}
    for mode in ["block", "strict"]:
        p = {}
        for name in ["real", "auto"]:
            x = hstack((inputs[name], added)).tocsr()
            p[name] = compute(rows, keys, x, y, uid, mode, seed_domains)
        report[mode] = scores(y, uid, p, compare)
        if mode == "block":
            mask = (NOW[y] == 1) & (NOW[seed[uid]] == 1)
            report["both_approve"] = scores(
                y[mask], uid[mask], {k: val[mask] for k, val in p.items()}, compare
            )
    pairs = Counter()
    for r in rows:
        if (
            packet[r["uid"]]["seed"]["id"] == 12
            and r["id"] == 32
            and r["field"] == "Address"
        ):
            pairs[int(ASK[seed[r["uid"]]]), int(ASK[r["y"]])] += 1
    report["invite_to_address"] = {str(k): v for k, v in sorted(pairs.items())}
    return report


if __name__ == "__main__":
    report = analyze()
    path = ROOT / "sensitivity.json"
    if "--check" in sys.argv:
        assert report == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(k, v["contrasts"]["real minus auto"]["ask"] if "contrasts" in v else v)
