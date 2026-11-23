"""Evaluate causal checkpoint placement on fresh human browser traces."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import study as source


BUDGET = 5000
OVERHEADS = (0, 1000, 2000, 3000, 4000)
DRAW_COUNT = 4000
VARIANTS = ("choose-date", "click-button", "click-checkboxes", "click-collapsible", "click-dialog",
            "click-pie", "click-tab", "click-test", "email-inbox", "enter-text", "focus-text",
            "social-media", "use-autocomplete")
METHODS = ("fixed1", "fixed2", "fixed3", "adaptive", "hindsight")


def family(task):
    return next((v for v in VARIANTS if task == v or task.startswith(v + "-")), task)


def assignment(path):
    tokens = path.rsplit("/", 1)[-1].rsplit("_", 2)
    return tokens[1] if len(tokens) == 3 else ""


def samples():
    tree = source.tree()
    original, audit = source.select_files(tree)
    first_lock = source.source_lock(original, audit)
    if json.loads((HERE.parent / "sample-lock.json").read_text()) != first_lock:
        raise ValueError("Original sampling frame differs")
    ids = {assignment(f["path"]) for _, f in original}
    blobs = {f["sha"] for _, f in original}
    remainder = [f for f in tree if assignment(f["path"]) not in ids and f["sha"] not in blobs]
    fresh, _ = source.select_files(remainder)
    fresh_ids = {assignment(f["path"]) for _, f in fresh}
    assert not ids & fresh_ids
    lock = {"revision": source.REVISION, "firstLockSha256": sha256((HERE.parent / "sample-lock.json").read_bytes()).hexdigest(),
            "protocolSha256": sha256((HERE / "design.md").read_bytes()).hexdigest(),
            "originalRecordings": len(original), "originalAssignments": len(ids),
            "freshRecordings": len(fresh), "freshAssignments": len(fresh_ids), "overlappingAssignments": 0,
            "freshPerTask": dict(sorted(Counter(t for t, _ in fresh).items())),
            "freshSelectionSha256": sha256(json.dumps([(f["path"], f["sha"]) for _, f in fresh],
                                                     separators=(",", ":")).encode()).hexdigest()}
    return original, fresh, lock


def operation_durations(doc):
    # The frozen original validator also checks an initial state, monotone
    # integer timestamps, native reward, capture events and recorded activity.
    validated = source.extract(doc)
    events = [s for s in doc["states"] if s.get("action")]
    ends = []
    last_boundary = None
    for i, event in enumerate(events):
        a = event["action"]
        if a.get("timing") != 3:
            continue
        if a["type"] == "click" or (a["type"] == "keyup" and a.get("keyCode") in source.NAV_KEYS):
            ends.append(event["time"])
            last_boundary = i
    # If the last meaningful operation committed and only passive event phases
    # remain, charge that tail to it. A terminal press can omit its bubble.
    tail = events if last_boundary is None else events[last_boundary + 1:]
    starts_operation = any(s["action"].get("timing") == 1 and s["action"]["type"] in
                           {"click", "mousedown", "keydown", "scroll"} for s in tail)
    if not ends or starts_operation:
        ends.append(validated["span"])
    else:
        ends[-1] = validated["span"]
    times = [e - a for a, e in zip([0] + ends[:-1], ends)]
    assert all(t >= 0 for t in times) and sum(times) == validated["span"]
    return times


def load(entry):
    # Reuse authenticated cache and the original identity/outcome validation.
    task, digest, row, error = source.recording(entry)
    if error:
        return task, digest, None, error
    raw = (source.CACHE / entry[1]["sha"]).read_bytes()
    if entry[1]["path"].endswith(".gz"):
        raw = gzip.decompress(raw)
    times = operation_durations(json.loads(raw))
    return task, digest, {"times": times, "span": row["span"], "fullReward": row["success"]}, None


def cell(n, previous):
    return (bisect_left((1, 2, 4), n), previous < 1000)


def quantile75(items):
    return sorted(items)[math.ceil(.75 * len(items)) - 1]


def predictor(training, heldout):
    pool, bins = [], defaultdict(list)
    for task, rows in training.items():
        if family(task) == heldout:
            continue
        for r in rows:
            for n, (prev, nxt) in enumerate(zip(r["times"], r["times"][1:]), 1):
                bins[cell(n, prev)].append(nxt)
                pool.append(nxt)
    if not pool:
        raise ValueError("No eligible out-of-family durations")
    default = quantile75(pool)
    return default, {k: quantile75(v) for k, v in bins.items() if len(v) >= 30}


def partitions(times, overhead, prediction):
    default, bins = prediction
    partitions = {}
    for width in (1, 2, 3):
        partitions["fixed" + str(width)] = [sum(times[i:i+width]) for i in range(0, len(times), width)]
    adaptive, current = [], 0
    for n, duration in enumerate(times, 1):
        current += duration
        # This decision reads only information available after operation n.
        if current + bins.get(cell(n, duration), default) > BUDGET - (overhead if adaptive else 0):
            adaptive.append(current)
            current = 0
            open_ops = False
        else:
            open_ops = True
    if open_ops:
        adaptive.append(current)
    partitions["adaptive"] = adaptive
    oracle, current, used = [], 0, False
    for duration in times:
        cap = BUDGET - (overhead if oracle else 0)
        if current + duration > cap and used:
            oracle.append(current)
            current, used = 0, False
            cap = BUDGET - overhead
        if duration > cap:
            partitions["hindsight"] = None
            break
        current += duration
        used = True
    else:
        oracle.append(current)
        partitions["hindsight"] = oracle
    return partitions


def evaluate(row, overhead, trained):
    parts = partitions(row["times"], overhead, trained)
    out = {}
    for method, lengths in parts.items():
        if lengths is None:
            out[method] = {"fits": False, "handoffs": None}
            continue
        assert sum(lengths) == row["span"]
        ok = all(t + (overhead if i else 0) <= BUDGET for i, t in enumerate(lengths))
        out[method] = {"fits": ok, "handoffs": len(lengths) - 1}
    for result in out.values():
        if result["fits"]:
            assert out["hindsight"]["fits"] and result["handoffs"] >= out["hindsight"]["handoffs"]
    return out


def record_sets(original, fresh):
    train, test = defaultdict(list), defaultdict(list)
    seen, audits = set(), {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for split, entries, dest in [("original", original, train), ("fresh", fresh, test)]:
            exclusions = Counter()
            for task, digest, row, error in pool.map(load, entries):
                if digest in seen:
                    exclusions["decoded-duplicate"] += 1
                    continue
                seen.add(digest)
                if error:
                    exclusions[error] += 1
                else:
                    dest[task].append(row)
            audits[split] = {"exclusions": dict(exclusions), "usable": sum(map(len, dest.values()))}
    return train, test, audits


def run(mode):
    original, fresh, lock = samples()
    lock_file = HERE / "sample-lock.json"
    if mode == "lock":
        content = json.dumps(lock, indent=2) + "\n"
        if lock_file.exists() and content != lock_file.read_text():
            raise ValueError("Existing sample lock differs")
        lock_file.write_text(content)
        print(f"Locked {len(fresh)} fresh recordings across {len(lock['freshPerTask'])} tasks")
        return
    if lock != json.loads(lock_file.read_text()):
        raise ValueError("Sample lock mismatch")
    train, test, audits = record_sets(original, fresh)
    report(train, test, audits, lock)


def paired(rows, ref):
    wins = losses = common_n = handoff_difference = 0
    for row in rows:
        a, b = row["policy"]["adaptive"], row["policy"][ref]
        wins += a["fits"] and not b["fits"]
        losses += b["fits"] and not a["fits"]
        if a["fits"] and b["fits"]:
            common_n += 1
            handoff_difference += a["handoffs"] - b["handoffs"]
    return {"adaptiveOnlyFits": wins, "comparisonOnlyFits": losses, "commonFit": common_n,
            "pooledCoverageDifference": (wins-losses) / len(rows),
            "meanAdaptiveMinusComparisonHandoffsCommonFit": handoff_difference / common_n if common_n else None}


def summarize(rows, overhead):
    summary = {"episodes": len(rows), "tasks": len({r["task"] for r in rows}),
               "uncutFit": sum(r["span"] <= BUDGET for r in rows), "methods": {}, "adaptiveComparisons": {}}
    for name in METHODS:
        complete = [r for r in rows if r["policy"][name]["fits"]]
        handoffs = [r["policy"][name]["handoffs"] for r in complete]
        summary["methods"][name] = {"fit": len(complete), "rate": len(complete) / len(rows),
                                    "handoffsOnFit": source.distribution(handoffs),
                                    "meanModeledLaborMsOnFit": mean(r["span"] + overhead*r["policy"][name]["handoffs"]
                                                                     for r in complete) if complete else None}
        if name != "adaptive":
            summary["adaptiveComparisons"][name] = paired(rows, name)
    return summary


def paired_interval(rows):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(int(r["policy"]["adaptive"]["fits"]) - int(r["policy"]["fixed2"]["fits"]))
    groups = list(tasks.values())
    observed = mean(mean(g) for g in groups)
    rng = random.Random(21879)
    estimates = []
    for _ in range(DRAW_COUNT):
        value = 0
        for g in rng.choices(groups, k=len(groups)):
            value += sum(rng.choices(g, k=len(g))) / len(g)
        estimates.append(value / len(groups))
    estimates.sort()
    return {"unit": "named task, then recording", "repetitions": DRAW_COUNT, "seed": 21879,
            "taskBalancedDifference": observed, "percentile95": [estimates[99], estimates[3899]]}


def report(training, test, audits, lock):
    trained = {family(t): predictor(training, family(t)) for t in test}
    result = {"sampleLockSha256": sha256((HERE / "sample-lock.json").read_bytes()).hexdigest(),
              "recordingAudit": audits, "fitCount": len(trained), "budgetMs": BUDGET, "scenarios": {}}
    for overhead in OVERHEADS:
        rows = [{"task": t, **r, "policy": evaluate(r, overhead, trained[family(t)])}
                for t, attempts in test.items() for r in attempts]
        cohorts = {"all": rows, "multipleOperations": [r for r in rows if len(r["times"]) >= 2],
                   "uncutOverFiveSeconds": [r for r in rows if r["span"] > BUDGET],
                   "atLeastSixOperations": [r for r in rows if len(r["times"]) >= 6]}
        result["scenarios"][str(overhead // 1000)] = {name: summarize(rr, overhead) for name, rr in cohorts.items() if rr}
        if overhead == 2000:
            main = cohorts["multipleOperations"]
            result["primaryContrast"] = paired_interval(main)
            result["primaryByTask"] = {
                t: {"eligible": len(group), "fullReward": sum(r["fullReward"] for r in group),
                    "fit": {m: sum(r["policy"][m]["fits"] for r in group) for m in METHODS}}
                for t in sorted(test) if (group := [r for r in main if r["task"] == t])}
            result["primaryByOutcome"] = {k: summarize(group, overhead) for k in ("fullReward", "other")
                                          if (group := [r for r in main if r["fullReward"] == (k == "fullReward")])}
            result["multiOperationCountDistribution"] = source.distribution([len(r["times"]) for r in main])
            result["crossFamilyFallbackQ75Ms"] = {f: p[0] for f, p in sorted(trained.items())}
    assert audits["fresh"]["usable"] + sum(audits["fresh"]["exclusions"].values()) == lock["freshRecordings"]
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "analyze"])
    run(parser.parse_args().mode)
