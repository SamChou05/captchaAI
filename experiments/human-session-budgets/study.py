"""Measure two-action visit budgets using public human MiniWoB++ recordings."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha1, sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".local"
REVISION = "6506e1a444f32af99c487bd59be5b925476d9108"
REPO = "stanfordnlp/miniwob-plusplus-demos"
TURK = {"2017-09-29_first-turk", "2017-10-16_second-turk", "2017-10-26_third-turk", "2017-11-05_fourth-turk"}
VISIT_MS = (3000, 5000, 10000, 15000)
OVERHEAD_MS = (0, 1000, 2000, 4000)
NAV_KEYS = {9, 13, 27, 33, 34, 35, 36, 37, 38, 39, 40}
MODIFIERS = {16, 17, 18, 20, 91, 92, 93, 144, 145, 224}
VALID_TYPES = {"click", "dblclick", "mousedown", "mouseup", "keydown", "keypress", "keyup", "scroll"}
DRAW_COUNT = 4000
BOOTSTRAP_SEED = 41951


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "captchaai-public-research"}), timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def tree():
    CACHE.mkdir(exist_ok=True)
    file = CACHE / "tree.json"
    if not file.exists():
        file.write_bytes(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1"))
    contents = json.loads(file.read_bytes())
    if contents["sha"] != REVISION or contents["truncated"]:
        raise ValueError("Incomplete or incorrect Git tree")
    return contents["tree"]


def select_files(entries):
    audit = Counter()
    by_task = defaultdict(list)
    seen_blobs, seen_records = set(), set()
    for f in sorted(entries, key=lambda f: f["path"]):
        parts = f["path"].split("/")
        if f["type"] != "blob" or not (f["path"].endswith(".json") or f["path"].endswith(".json.gz")):
            continue
        audit["repositoryRecordFiles"] += 1
        if len(parts) != 3 or parts[0] not in TURK:
            continue
        audit["datedTurkFiles"] += 1
        _, task, file = parts
        if task in {"enter-password", "login-user", "login-user-popup"}:
            audit["excludedLoginPassword"] += 1
            continue
        m = re.fullmatch(re.escape(task) + r"_([A-Z0-9]{20,})_d([0-9]+)\.json(?:\.gz)?", file)
        if m is None:
            audit["excludedProvenanceFilename"] += 1
            continue
        assignment, trial = m.groups()
        ident = (task, assignment, int(trial))
        if f["sha"] in seen_blobs or ident in seen_records:
            audit["duplicatesInFrame"] += 1
            continue
        seen_blobs.add(f["sha"])
        seen_records.add(ident)
        by_task[task].append((sha256(f["path"].encode()).digest(), assignment, f))
        audit["uniqueEligibleRecordings"] += 1
    selected = []
    for task, candidates in sorted(by_task.items()):
        assignments = set()
        for _, assignment, f in sorted(candidates, key=lambda row: row[0]):
            if assignment not in assignments:
                selected.append((task, f))
                assignments.add(assignment)
            if len(assignments) == 10:
                break
    return selected, dict(sorted(audit.items()))


def source_lock(selected, audit):
    return {"revision": REVISION, "designSha256": sha256((ROOT / "design.md").read_bytes()).hexdigest(),
            "samplingFrame": audit, "taskCount": len({task for task, _ in selected}),
            "sampledFiles": len(selected), "byTask": dict(sorted(Counter(t for t, _ in selected).items())),
            "selectedPathsAndBlobIdsSha256": sha256(json.dumps(
                [(f["path"], f["sha"]) for _, f in selected], separators=(",", ":")).encode()).hexdigest()}


def recording(entry):
    task, f = entry
    file = CACHE / f["sha"]
    if not file.exists():
        data = fetch(f"https://raw.githubusercontent.com/{REPO}/{REVISION}/" + quote(f["path"]))
        tmp = CACHE / (f["sha"] + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(file)
    data = file.read_bytes()
    if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != f["sha"]:
        raise ValueError("Asset content mismatch")
    if f["path"].endswith(".gz"):
        data = gzip.decompress(data)
    doc = json.loads(data)
    digest = sha256(json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    try:
        # Some early AMT recorder versions identify the task only in the path.
        alias = doc.get("taskName", task) != task
        row = extract(doc)
        return task, digest, row, "internal task identity differs" if alias else None
    except ValueError as e:
        return task, digest, None, str(e)


def extract(doc):
    states = doc["states"]
    if not states or states[0].get("action"):
        raise ValueError("missing initial state")
    clock = [s["time"] for s in states]
    if any(type(x) is not int or x < 0 for x in clock) or any(a > b for a, b in zip(clock, clock[1:])):
        raise ValueError("invalid clock")
    reward = doc.get("rawReward")
    if type(reward) not in (int, float) or not math.isfinite(reward):
        raise ValueError("missing finite raw reward")
    events = [(s["time"], s["action"]) for s in states if s.get("action") and s["action"].get("timing") == 1]
    if any(a["type"] not in VALID_TYPES for _, a in events):
        raise ValueError("unsupported captured event")
    endpoints = []
    active = None

    def start(kind, t):
        nonlocal active
        endpoints.append(t)
        active = kind

    for t, a in events:
        typ = a["type"]
        if typ == "mousedown":
            start("down", t)
        elif typ == "mouseup":
            if active == "down":
                endpoints[-1] = t
                active = "up"
            else:
                start("up", t)
        elif typ == "click":
            if active in {"down", "up"}:
                endpoints[-1] = t
                active = None
            else:
                start(None, t)
        elif typ == "scroll":
            if active == "scroll":
                endpoints[-1] = t
            else:
                start("scroll", t)
        elif typ == "keydown":
            code = a.get("keyCode")
            if code in MODIFIERS:
                continue
            if code in NAV_KEYS:
                start("navigation", t)
            elif active == "typing":
                endpoints[-1] = t
            else:
                start("typing", t)
        elif typ in {"keyup", "keypress"} and active in {"typing", "navigation"}:
            endpoints[-1] = t
    if not endpoints:
        raise ValueError("no countable action")
    first = endpoints[0]
    cuts = endpoints[1::2]
    if len(endpoints) % 2:
        cuts.append(endpoints[-1])
    cuts[-1] = clock[-1]
    durations = [right - left for left, right in zip([0] + cuts[:-1], cuts)]
    assert all(v >= 0 for v in durations) and sum(durations) == clock[-1]
    return {"actions": len(endpoints), "chunks": durations, "span": clock[-1], "firstCaptured": events[0][0],
            "firstAction": first, "tail": clock[-1] - endpoints[-1], "success": reward == 1}


def run(mode):
    selected, audit = select_files(tree())
    lock = source_lock(selected, audit)
    lockfile = ROOT / "sample-lock.json"
    if mode == "lock":
        data = json.dumps(lock, indent=2) + "\n"
        if lockfile.exists() and lockfile.read_text() != data:
            raise ValueError("Refusing to overwrite a different sample lock")
        lockfile.write_text(data)
        print(f"Locked {len(selected)} records across {lock['taskCount']} tasks")
        return
    if json.loads(lockfile.read_text()) != lock:
        raise ValueError("Lock mismatch")
    records, aliases = defaultdict(list), []
    exclusions, digests = Counter(), set()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for task, digest, row, error in pool.map(recording, selected):
            if digest in digests:
                exclusions["duplicate decoded record"] += 1
                continue
            digests.add(digest)
            if error:
                exclusions[error] += 1
                if row is not None:
                    aliases.append(row)
            else:
                records[task].append(row)
    summarize(records, lock, exclusions, aliases)


def distribution(values):
    values = sorted(values)
    if not values:
        return None

    def quantile(p):
        i = (len(values) - 1) * p
        return round(values[math.floor(i)] * (1 - i % 1) + values[math.ceil(i)] * (i % 1), 3)

    return {"count": len(values), "mean": round(mean(values), 3), "p10": quantile(.10),
            "p50": quantile(.5), "p90": quantile(.90), "max": values[-1]}


def budget_counts(rows, budget, overhead):
    chunk_count = sum(len(r["chunks"]) for r in rows)
    passing = [sum(c + (overhead if i else 0) <= budget for i, c in enumerate(r["chunks"])) for r in rows]
    return {"wholeWithinBudget": sum(r["span"] <= budget for r in rows), "chunksWithinBudget": sum(passing),
            "totalChunks": chunk_count, "allChunksWithinBudget": sum(x == len(r["chunks"]) for x, r in zip(passing, rows)),
            "episodes": len(rows)}


def clustered_rates(by_task):
    # Equal weight to each family, then each recorded attempt in that family.
    # Bundle the chunk pass fraction, all-chunks pass, and uncut pass across
    # budgets for each attempt, so they always travel together during draws.
    groups = []
    for records in by_task.values():
        group = []
        for r in records:
            cells = []
            for b in VISIT_MS:
                x = sum(c <= b for c in r["chunks"])
                cells.extend((x / len(r["chunks"]), int(x == len(r["chunks"])), int(r["span"] <= b)))
            group.append(cells)
        groups.append(group)
    observed = [mean(mean(col) for col in columns) for columns in zip(*(list(zip(*g)) for g in groups))]
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [[] for _ in observed]
    for _ in range(DRAW_COUNT):
        total = [0.0] * len(observed)
        for group in rng.choices(groups, k=len(groups)):
            sample = rng.choices(group, k=len(group))
            for i, col in enumerate(zip(*sample)):
                total[i] += sum(col) / len(group)
        for i, value in enumerate(total):
            draws[i].append(value / len(groups))
    for d in draws:
        d.sort()
    return {str(b // 1000): {key: {"rate": round(observed[i*3+j], 5),
                                      "hierarchicalPercentile95": [round(draws[i*3+j][int(p*DRAW_COUNT)-1], 5)
                                                                   for p in (.025, .975)]}
                             for j, key in enumerate(("chunkFit", "everyChunkFits", "wholeFits"))}
            for i, b in enumerate(VISIT_MS)}


def subset(families):
    flat = [r for group in families.values() for r in group]
    if not flat:
        return {"episodes": 0, "tasks": 0}
    budgets = {}
    for budget in VISIT_MS:
        passed_first = [r for r in flat if len(r["chunks"]) > 1 and r["chunks"][0] <= budget]
        allowance = [budget - max(r["chunks"][1:]) for r in passed_first]
        fam_counts = [budget_counts(group, budget, 0) for group in families.values()]
        budgets[str(budget//1000)] = {
            "byOverheadSeconds": {str(h//1000): budget_counts(flat, budget, h) for h in OVERHEAD_MS},
            "multivisitEpisodesWhoseFirstChunkFits": len(passed_first),
            "laterOverheadHeadroomMsGivenFirstFits": distribution(allowance),
            "tasksWithAnyAllChunksFitEpisode": sum(c["allChunksWithinBudget"] > 0 for c in fam_counts),
            "tasksWithEveryEpisodeAllChunksFit": sum(c["allChunksWithinBudget"] == c["episodes"] for c in fam_counts),
        }
    return {"tasks": len(families), "episodes": len(flat), "rawRewardOne": sum(r["success"] for r in flat),
            "actions": distribution([r["actions"] for r in flat]),
            "handoffs": distribution([len(r["chunks"])-1 for r in flat]),
            "wholeMs": distribution([r["span"] for r in flat]),
            "allChunksMs": distribution([c for r in flat for c in r["chunks"]]),
            "laterChunksMs": distribution([c for r in flat for c in r["chunks"][1:]]),
            "firstChunkMs": distribution([r["chunks"][0] for r in flat]),
            "firstCapturedMs": distribution([r["firstCaptured"] for r in flat]),
            "firstGroupedActionMs": distribution([r["firstAction"] for r in flat]),
            "observedTailMs": distribution([r["tail"] for r in flat]), "budgetSeconds": budgets,
            "taskBalanced": clustered_rates(families)}


def summarize(records, lock, exclusions, aliases):
    result = {"sampleLockSha256": sha256((ROOT / "sample-lock.json").read_bytes()).hexdigest(),
              "sampled": lock["sampledFiles"], "exclusions": dict(exclusions), "groups": {}, "byTask": {},
              "bootstrap": {"draws": DRAW_COUNT, "seed": BOOTSTRAP_SEED, "units": ["task", "recording"]}}
    for name, min_actions in [("allUsable", 1), ("multipleVisits", 3), ("atLeastSixActions", 6)]:
        subset_by_task = {t: [r for r in rows if r["actions"] >= min_actions] for t, rows in records.items()}
        result["groups"][name] = subset({t: rows for t, rows in subset_by_task.items() if rows})
    for task in sorted(lock["byTask"]):
        rows = records[task]
        long = [r for r in rows if r["actions"] >= 3]
        result["byTask"][task] = {"sampled": lock["byTask"][task], "usable": len(rows),
                                  "rawRewardOne": sum(r["success"] for r in rows), "multipleVisits": len(long),
                                  "multivisitBudget": {str(b//1000): budget_counts(long, b, 0) for b in VISIT_MS}}
    flat = [r for group in records.values() for r in group if r["actions"] >= 3]
    result["multiVisitByOutcome"] = {name: {str(b//1000): budget_counts([r for r in flat if r["success"] == success], b, 0)
                                          for b in VISIT_MS}
                                     for name, success in [("fullReward", True), ("otherReward", False)]}
    flat_with_aliases = flat + [r for r in aliases if r["actions"] >= 3]
    result["directoryAliasSensitivity"] = {
        "additionalUsableEpisodes": len(aliases),
        "multivisitIncludingAlias": {str(b//1000): budget_counts(flat_with_aliases, b, 0) for b in VISIT_MS}}
    # Post hoc robustness check: many named benchmark tasks are minor variants.
    # Pool those variants before resampling the wider families and their records.
    variants = ("choose-date", "click-button", "click-checkboxes", "click-collapsible", "click-dialog",
                "click-pie", "click-tab", "click-test", "email-inbox", "enter-text", "focus-text",
                "social-media", "use-autocomplete")
    families = defaultdict(list)
    for task, rows in records.items():
        base = next((name for name in variants if task == name or task.startswith(name + "-")), task)
        multi = [r for r in rows if r["actions"] >= 3]
        if multi:
            families[base].extend(multi)
    result["pooledVariantSensitivity"] = {"familyCount": len(families), "taskBalanced": clustered_rates(families)}
    assert result["groups"]["allUsable"]["episodes"] + sum(exclusions.values()) == lock["sampledFiles"]
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "analyze"])
    run(parser.parse_args().mode)
