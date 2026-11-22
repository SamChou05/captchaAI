"""Do archived realism votes favor the actual recorded event?"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import load
from provenance import read_pairs, score
from screen import clusters, rate


def read_sheet(records, file):
    lines = file.read_text().splitlines()
    return {
        uid: x
        for record, line in zip(records, lines, strict=True)
        for uid, x in zip(record["ids"], line, strict=True)
    }


def gather(folder, require_second=True):
    c, _, edges = load()
    packet = json.loads((folder / "outcome.json").read_text())
    codes = read_sheet(packet, folder / "outcome/answers.txt")
    file = folder / "outcome/second.txt"
    if require_second:
        second = read_sheet(packet, file)
    else:
        second = codes
    order = json.loads(Path("order.json").read_text())
    with open("events.tsv") as f:
        truth = {order[int(k)]: v for k, v, _ in csv.reader(f, delimiter="\t")}
    direct = read_pairs()
    qwen = {
        r["id"]: r["p_yes"]
        for r in map(json.loads, (folder / "qwen.jsonl").read_text().splitlines())
    }
    qref = {
        r["id"]: r["p_yes"]
        for r in map(json.loads, Path("qwen.jsonl").read_text().splitlines())
    }
    desc = json.loads((folder / "descriptors.json").read_text())
    measures = {"pixel": 0, "motion_region": 1, "end_region": 2}
    assessors = {}
    for condition in ("ratings", "reference"):
        file = folder / condition / "answers.txt"
        if file.exists() and len(file.read_text().splitlines()) == len(packet):
            assessors[condition] = read_sheet(packet, file)
    stats = Counter(
        crops=len(codes),
        agree=sum(x == second[k] for k, x in codes.items()),
        indeterminate=sum("?" in (x, second[k]) for k, x in codes.items()),
        qwen_matches_first=sum(
            x == ("Y" if qwen[k] > 0.5 else "N") for k, x in codes.items()
        ),
    )
    answers = {}
    for uid, ans in codes.items():
        agree = ans == second[uid] and ans in "YN"
        if uid in truth:
            stats["real"] += 1
            stats["real_correct_both"] += int(agree and ans == truth[uid])
            stats["qwen_real_correct"] += int((truth[uid] == "Y") == (qref[uid] > 0.5))
        answers[uid] = ans if agree else "?"
    rows = []
    for r, a, b in json.loads((folder / "cases.json").read_text()):
        if r not in truth:
            continue
        stats["pairs"] += 1
        if "?" in (answers[a], answers[b]):
            stats["ambiguous"] += 1
            continue
        target = truth[r]
        if answers[a] == answers[b]:
            stats["both_correct" if answers[a] == target else "both_wrong"] += 1
            continue
        stats["decisive"] += 1
        # Orient a as the clip that matches the independently coded event.
        if answers[a] != target:
            a, b = b, a
        x, y, z, w = edges[a][b]
        assert min(x + y, z + w) >= 5
        pred = {
            "human_blind": x / (x + y),
            "human_ref": z / (z + w),
            "majority_blind": score(x - y),
            "majority_ref": score(z - w),
        }
        auto = {}
        for name, slot in measures.items():
            auto[name] = (
                desc[str(a)]["reference"][slot] - desc[str(b)]["reference"][slot]
            )
        auto["qwen_known_event"] = (1 if target == "Y" else -1) * (qwen[a] - qwen[b])
        auto["qwen_read_reference"] = (qref[r] - 0.5) * (qwen[a] - qwen[b])
        if (a, b) in direct:
            pred["codex_pair"] = direct[a, b]
        for mode, ranks in assessors.items():
            auto["codex_" + mode] = (int(ranks[a]) - int(ranks[b])) / 9
        pred.update({k: score(v) for k, v in auto.items()})
        rows.append(
            {
                "real": r,
                "prompt": c["meta"][r][0],
                "a": a,
                "b": b,
                "votes": [x, y, z, w],
                "picks": pred,
                "diff": auto,
            }
        )
    return stats, rows


def summarize(rows):
    seq = Counter(row["real"] for row in rows)
    w = np.array([1 / seq[r["real"]] for r in rows])
    groups = clusters([r["prompt"] for r in rows])
    methods = set.intersection(*(set(r["picks"]) for r in rows))
    out = {"pairs": len(rows), "scenes": len(seq)}
    ref = np.array([r["picks"]["human_ref"] for r in rows])
    for key in sorted(methods):
        vals = np.array([r["picks"][key] for r in rows])
        out[key] = {
            "item_mean": float(vals.mean()),
            "scenario_mean": rate(vals * w, w, groups),
            "ref_vote_minus_this": rate(w * (ref - vals), w, groups),
        }
    return out


def run(folder, require_second):
    stats, rows = gather(folder, require_second)
    out = {"counts": stats, "all": summarize(rows)}
    subset = [s for s in rows if "codex_pair" in s["picks"]]
    if subset:
        out["paired"] = summarize(subset)
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(json.dumps(run(folder, "--one" not in sys.argv), indent=2))
