"""Paired first versus later trials from submitted MiniWoB++ AMT assignments."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import posixpath
import re
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive"))
import adaptive

source = adaptive.source
TRIALS = (1, 2, 5)
METRICS = ("firstInput", "firstCaptured", "firstGrouped", "firstTwo", "fullReward", "readyInFive")
BINARY = ("fullReward", "readyInFive")
DRAWS = 4000


def sample():
    original, second, prior_lock = adaptive.samples()
    if prior_lock != json.loads((HERE.parent / "adaptive" / "sample-lock.json").read_text()):
        raise ValueError("Prior run lock mismatch")
    prior_ids = {adaptive.assignment(f["path"]) for _, f in original + second}
    groups = defaultdict(dict)
    conflicts = 0
    for f in sorted(source.tree(), key=lambda f: f["path"]):
        p = f["path"].split("/")
        if f["type"] != "blob" or len(p) != 3 or p[0] not in source.TURK or p[1] in {"login-user", "login-user-popup", "enter-password"}:
            continue
        m = re.fullmatch(re.escape(p[1]) + r"_([A-Z0-9]{20,})_d([0-9]+)\.json(?:\.gz)?", p[2])
        if m is None or m[1] in prior_ids:
            continue
        group = groups[p[1], m[1]]
        trial = int(m[2])
        if trial not in group:
            group[trial] = f
        elif f["sha"] != group[trial]["sha"]:
            conflicts += 1
    tasks = defaultdict(list)
    for (task, assignment), group in groups.items():
        key = sha256((task + "/" + assignment).encode()).hexdigest()
        tasks[task].append((key, assignment, group))
    selected = [(task, assignment, group) for task, members in sorted(tasks.items())
                for _, assignment, group in sorted(members)[:48]]
    if len({assignment for _, assignment, _ in selected}) != len(selected):
        raise ValueError("Same assignment in several tasks")
    fingerprint = [[task, assignment, [group[k]["sha"] if k in group else None for k in TRIALS]]
                   for task, assignment, group in selected]
    lock = {"revision": source.REVISION, "designSha256": sha256((HERE / "design.md").read_bytes()).hexdigest(),
            "priorAssignmentsExcluded": len(prior_ids), "eligibleNewAssignments": len(groups),
            "selectedAssignments": len(selected), "byTask": dict(Counter(t for t, _, _ in selected)),
            "filesAvailable": {str(k): sum(k in group for _, _, group in selected) for k in TRIALS},
            "conflictingBlobsAtSameLogicalTrialInFrame": conflicts,
            "selectionSha256": sha256(json.dumps(fingerprint, separators=(",", ":")).encode()).hexdigest()}
    return selected, lock


def measure(doc):
    # Reward can be known for an empty interaction log. Preserve that result.
    reward = doc.get("rawReward")
    out = {k: None for k in METRICS}
    if type(reward) in (int, float) and -1 <= reward <= 1:
        out["fullReward"] = reward == 1
    try:
        r = source.extract(doc)
    except ValueError as e:
        if not doc.get("states") and out["fullReward"] is False:
            out["readyInFive"] = False
        if str(e) == "no countable action" and out["fullReward"] is not None:
            out["readyInFive"] = out["fullReward"] and doc["states"][-1]["time"] <= 5000
        return out, str(e)
    acts = [s["time"] for s in doc["states"] if s.get("action") and s["action"].get("timing") == 1
            and s["action"]["type"] in {"mousedown", "click", "keydown"}]
    out.update(firstInput=acts[0] if acts else None, firstCaptured=r["firstCaptured"], firstGrouped=r["firstAction"],
               firstTwo=r["chunks"][0] if r["actions"] >= 2 else None,
               readyInFive=r["chunks"][0] <= 5000 and (r["actions"] >= 2 or r["success"]))
    return out, None


def load_item(pair):
    task, f = pair
    _, digest, _, flag = source.recording(pair)
    if flag == "internal task identity differs":
        return digest, {k: None for k in METRICS}, flag
    data = (source.CACHE / f["sha"]).read_bytes()
    if f["path"].endswith(".gz"):
        data = gzip.decompress(data)
    row, error = measure(json.loads(data))
    return digest, row, error


def load_groups(selected):
    chosen = [(i, k, (task, group[k])) for i, (task, _, group) in enumerate(selected)
              for k in TRIALS if k in group]
    rows = [{"task": task} for task, _, _ in selected]
    problems, previously_seen = Counter(), set()
    with ThreadPoolExecutor(max_workers=14) as pool:
        for (i, k, _), (digest, row, flag) in zip(chosen, pool.map(load_item, [c[2] for c in chosen])):
            # Repeated exact traces cannot provide a separate trial measurement.
            if digest in previously_seen:
                problems["duplicate decoded recording"] += 1
                continue
            previously_seen.add(digest)
            rows[i][k] = row
            if flag:
                problems[flag] += 1
    return rows, dict(problems)


def duplicate_audit(selected):
    # A Git blob hash covers the gzip header too. Different bytes need not
    # imply different participant measurements. Check every selected variant.
    lookup = {(t, f["path"].rsplit("/", 1)[-1].removesuffix(".gz")): f
              for t, _, groups in selected for k, f in groups.items() if k in TRIALS}
    records = []
    for f in source.tree():
        p = f["path"].split("/")
        if len(p) == 3 and p[0] in source.TURK and f["type"] == "blob":
            original = lookup.get((p[1], p[2].removesuffix(".gz")))
            if original is not None and f["sha"] != original["sha"]:
                records.append(((p[1], original), (p[1], f)))
    counts = Counter()
    entries = {f["path"]: f for f in source.tree()}
    def resolve(item):
        task, f = item
        # Many apparently different blobs are checked-in relative symlinks
        # pointing to the original demo. Resolve using the pinned Git tree.
        for _ in range(8):
            if f["mode"] != "120000":
                return task, f
            cache = source.CACHE / f["sha"]
            if cache.exists():
                contents = cache.read_bytes()
            else:
                contents = source.fetch(f"https://raw.githubusercontent.com/{source.REPO}/{source.REVISION}/" + f["path"])
                cache.write_bytes(contents)
            if source.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest() != f["sha"]:
                raise ValueError("Unexpected pinned symlink blob")
            name = posixpath.normpath(posixpath.join(posixpath.dirname(f["path"]), contents.decode()))
            f = entries[name]
        raise ValueError("Symlink cycle in archive")
    paths = {f["path"]: (task, f) for pair in records for task, f in pair}
    with ThreadPoolExecutor(max_workers=12) as pool:
        resolved = dict(zip(paths, pool.map(resolve, paths.values())))
        by_sha = {f["sha"]: (t, f) for t, f in resolved.values()}
        decoded = dict(zip(by_sha, pool.map(load_item, by_sha.values())))
    for (_, left), (_, right) in records:
        a = decoded[resolved[left["path"]][1]["sha"]]
        b = decoded[resolved[right["path"]][1]["sha"]]
        counts["symlinkVariants"] += right["mode"] == "120000"
        counts["differentCompressedBlobs"] += 1
        counts["differentDecodedContents"] += a[0] != b[0]
        counts["differentTimingOutcomeMetrics"] += a[1:] != b[1:]
    return dict(counts)


def observed(r, trial, metric):
    return r.get(trial, {}).get(metric)


def contrast(rows, later, metric, bootstrap=False):
    diffs, low, high = defaultdict(list), 0, 0
    wins = losses = 0
    for r in rows:
        a, b = observed(r, 1, metric), observed(r, later, metric)
        if a is not None and b is not None:
            diffs[r["task"]].append(b-a)
            wins += b > a
            losses += b < a
        if metric in BINARY:
            low += (0 if b is None else b) - (1 if a is None else a)
            high += (1 if b is None else b) - (0 if a is None else a)
    flat = [x for vals in diffs.values() for x in vals]
    result = {"allAssignments": len(rows), "observedPairs": len(flat), "higher": wins, "lower": losses,
              "pairedMean": mean(flat) if flat else None, "pairedMedian": median(flat) if flat else None,
              "equalTaskMean": mean(mean(g) for g in diffs.values()) if flat else None}
    if metric in BINARY and rows:
        result["allAssignmentDifferenceBounds"] = [low / len(rows), high / len(rows)]
    if bootstrap and flat:
        rng = random.Random(72813)
        groups = list(diffs.values())
        resampled = sorted(sum(sum(rng.choices(g, k=len(g))) / len(g) for g in rng.choices(groups, k=len(groups)))
                           / len(groups) for _ in range(DRAWS))
        result["equalTaskPercentile95"] = [resampled[99], resampled[3899]]
    return result


def summarize(rows, lock, errors, duplicates):
    report = {"sampleLockSha256": sha256((HERE / "sample-lock.json").read_bytes()).hexdigest(),
              "assignmentCount": len(rows), "issuesAcrossLoadedTrials": errors, "selectedDuplicateAudit": duplicates, "trialLevels": {},
              "pairedComparisons": {}, "fullRewardPairSensitivity": {}, "firstInputChangeByTask": {}}
    for t in TRIALS:
        stats = {}
        for metric in METRICS:
            vals = [v for r in rows if (v := observed(r,t,metric)) is not None]
            stats[metric] = {"measured": len(vals), "missing": len(rows)-len(vals),
                             "mean": mean(vals) if vals else None, "median": median(vals) if vals else None}
            if metric in BINARY:
                stats[metric]["true"] = sum(vals)
        report["trialLevels"][str(t)] = stats
    for k in (2, 5):
        key = f"d{k}MinusD1"
        report["pairedComparisons"][key] = {m: contrast(rows, k, m, bootstrap=True) for m in METRICS}
        passed = [r for r in rows if observed(r,1,"fullReward") is True and observed(r,k,"fullReward") is True]
        report["fullRewardPairSensitivity"][key] = contrast(passed, k, "firstInput")
        report["firstInputChangeByTask"][key] = {t: contrast([r for r in rows if r["task"] == t], k, "firstInput")
                                                 for t in sorted(lock["byTask"])}
    (HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run(mode):
    selected, lock = sample()
    lock_file = HERE / "sample-lock.json"
    if mode == "lock":
        content = json.dumps(lock, indent=2) + "\n"
        if lock_file.exists() and lock_file.read_text() != content:
            raise ValueError("Existing sample lock differs")
        lock_file.write_text(content)
        print(f"Locked {len(selected)} assignments, {sum(lock['filesAvailable'].values())} trial files")
        return
    if json.loads(lock_file.read_text()) != lock:
        raise ValueError("Sample commitment mismatch")
    rows, errors = load_groups(selected)
    summarize(rows, lock, errors, duplicate_audit(selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "analyze"])
    run(parser.parse_args().mode)
