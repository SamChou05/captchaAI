"""Paired, CPU-only ranking of previously unseen human web-task targets."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "2"

from collections import Counter, defaultdict
import argparse
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits
from prepare import LOCAL, ROOT, digest
from fetch import REVISION

ARMS = ("full", "local", "wrong", "none")
CONDITIONS = (("full", "full"), ("local", "local"), ("local", "full"), ("full", "local"),
              ("wrong", "wrong"), ("none", "none"))
STOP = set("a an and as at by for from in into of on or the to with is it my i me be that this then please".split())
TAGS = "a button input select option textarea img svg path div span label li td p text ul form h1 h2 h3".split()
ROLES = "link button textbox combobox option checkbox radio tab menuitem listbox searchbox spinbutton slider switch row cell heading img".split()
TYPES = "text search submit button checkbox radio email number date password tel month reset".split()
OPS = "CLICK TYPE SELECT HOVER ENTER PRESS".split()
CUES = [set(x.split()) for x in (
    "next continue proceed submit confirm apply save done", "find search browse filter sort results",
    "from to destination origin location city zip address", "date day month year calendar time check",
    "guest adult child person passengers quantity people rooms", "open menu select more view choose show",
    "sign log login account email password", "remove delete close cancel clear back previous",
    "add cart book buy reserve checkout pay", "price cost lowest best low high rating")]
# Ordered genuine history features. Categorical dictionaries contain generic
# public control types only. Identifiers and website names never enter the model.
CAT_COLS = [0, 1, 2, 3]


def cat(value, names):
    try:
        return names.index(value) + 1
    except ValueError:
        return 0


@lru_cache(maxsize=50000)
def tokenize(text):
    return tuple(w for w in text.split() if w not in STOP)


def split_manifest(records):
    assert len({r["key"] for r in records}) == len(records)
    sites = defaultdict(list)
    seen_goals, seen_actions = set(), set()
    removed = 0
    for r in sorted(records, key=lambda r: digest("dedup/" + r["key"])):
        if r["goal"] in seen_goals or seen_actions.intersection(r["actions"]):
            removed += 1
            continue
        seen_goals.add(r["goal"])
        seen_actions.update(r["actions"])
        sites[r["site"]].append(r)
    ordered_sites = sorted(sites, key=lambda x: digest("heldsite/" + x))
    held_sites = set(ordered_sites[:max(1, len(sites) // 5)])
    splits = {"train": [], "within": [], "unseen": []}
    for site, rows in sites.items():
        rows = sorted(rows, key=lambda r: digest("heldtask/" + r["key"]))
        if site in held_sites:
            splits["unseen"].extend(rows)
        else:
            n = max(1, len(rows) // 4) if len(rows) >= 2 else 0
            splits["within"].extend(rows[:n])
            splits["train"].extend(rows[n:])
    return {k: sorted(v, key=lambda r: r["key"]) for k, v in splits.items()}, removed


def load_task(directory, key):
    with gzip.open(directory / (key + ".json.gz"), "rt") as f:
        return json.load(f)


def frozen_inputs():
    directory = LOCAL / "tasks" / (LOCAL / "prepared").read_text()
    assert directory.name == digest((ROOT / "prepare.py").read_text() + (LOCAL / "raw/sources.json").read_text())[:16]
    manifest = json.loads((directory / "manifest.json").read_text())
    splits, removed = split_manifest(manifest)
    spec = {
        "sourceRevision": REVISION, "sourceShards": json.loads((LOCAL / "raw/sources.json").read_text()),
        "fileHashes": {p: digest((ROOT / p).read_text()) for p in (
            "prepare.py", "fetch.py", "study.py", "design.md", "requirements.txt")},
        "eligibleSplits": {k: [r["key"] for r in v] for k, v in splits.items()},
        "normalizedGoalOrActionDuplicatesRemoved": removed, "sklearn": sklearn_version,
    }
    return directory, splits, spec


def choose_donor(current, train):
    candidates = [r for r in train if r["key"] != current["key"]]
    site = [r for r in candidates if r["site"] == current["site"]]
    domain = [r for r in candidates if r["domain"] == current["domain"]]
    pool = site or domain or candidates
    index = int(digest("donor/" + current["key"])[:10], 16) % len(pool)
    return pool[index]["key"]


def histories(events, donor, index):
    # No use of the current or future event at inference, even if its target is missing.
    prefix = events[:index]
    boundary = index - index % 2
    local = prefix[boundary:]
    if not donor:
        raise ValueError("Empty negative-control donor")
    wrong = [donor[i % len(donor)] for i in range(boundary)] + local
    return {"full": prefix, "local": local, "wrong": wrong, "none": []}


def event_context(events, goal):
    last = events[-1] if events else ("", "", "")
    recent = set(tokenize(last[2]))
    earlier = set()
    for event in events[:-1]:
        earlier.update(tokenize(event[2]))
    covered = recent | earlier
    return (cat(last[0], OPS), cat(last[1], ROLES), recent, earlier, covered,
            [set(tokenize(e[2])) for e in events[-4:]], len(covered & goal))


def fields(candidate, goal, query, t):
    tag, role, typ, aria, text, context, position = candidate
    a, b, c = map(tokenize, (aria, text, context))
    own, visible, adjacent = set(a), set(b), set(c)
    all_words = own | visible | adjacent
    matched = all_words & goal
    placements = [i / max(1, len(query) - 1) for i, w in enumerate(query) if w in matched]
    numeric = {w for w in all_words if w.isdigit()}
    cue = [bool(all_words & group) for group in CUES]
    effective = role or {"a": "link", "button": "button", "input": "textbox", "select": "combobox"}.get(tag, "")
    # Grouped HTML tag/role features are categorical. The model can also learn
    # transitions between a previous selected control and this candidate's role.
    row = [cat(tag, TAGS), cat(role, ROLES), cat(typ, TYPES), cat(effective, ROLES),
           position, t, t % 2, len(a), len(b), len(c), len(own & goal), len(visible & goal),
           len(adjacent & goal), len(matched), len(matched) / max(1, len(all_words)),
           len(matched) / max(1, len(goal)), len(numeric), len(numeric & goal),
           min(placements, default=-1), max(placements, default=-1), *cue]
    return row, all_words, matched


def history_features(tokens, matched, ctx, candidate_role):
    op, role, last, earlier, covered, recent_steps, goals_done = ctx
    return [op, role, role != 0 and role == candidate_role, goals_done, len(tokens & last),
            len(tokens & earlier), len(matched - covered), len(matched & covered),
            len(tokens & covered) / max(1, len(tokens)),
            max((len(tokens & item) / max(1, len(tokens | item)) for item in recent_steps), default=0)]


def matrices(task, donor, modes, training):
    query = tokenize(task["goal"])
    goal = set(query)
    for t, step in enumerate(task["steps"]):
        candidates, annotations = step["c"], set(step["p"])
        visible = [i for i, candidate in enumerate(candidates) if candidate[0]]
        positives = {j for j, i in enumerate(visible) if i in annotations}
        candidates = [candidates[i] for i in visible]
        if training and (not positives or len(positives) == len(candidates)):
            continue
        if not candidates:
            yield {m: None for m in modes}, [], [], len(positives)
            continue
        static = [fields(c, goal, query, t) for c in candidates]
        keep = list(range(len(candidates)))
        if training:
            neg = [i for i in keep if i not in positives]
            # The input order is SHA-shuffled before grading information is attached.
            uniform = set(neg[:16])
            hard = sorted((i for i in neg if i not in uniform), key=lambda i: -len(static[i][2]))[:16]
            keep = sorted(positives | uniform | set(hard))
        all_events = histories(task["history"], donor, t)
        rows = {}
        for m in modes:
            ctx = event_context(all_events[m], goal)
            # One numeric matrix per history exposure. Same underlying labels,
            # candidates, and ordering in all conditions.
            arr = [static[i][0] + history_features(static[i][1], static[i][2], ctx, static[i][0][3])
                   for i in keep]
            rows[m] = np.asarray(arr, dtype=np.float32)
        y = np.asarray([i in positives for i in keep], dtype=np.uint8)
        yield rows, y, keep, len(positives)


def read_histories(directory, train):
    return {r["key"]: load_task(directory, r["key"])["history"] for r in train}


def train_models(directory, train, donors):
    x = {m: [] for m in ARMS}
    labels, weights = [], []
    for j, r in enumerate(train):
        task = load_task(directory, r["key"])
        donor = donors[choose_donor(r, train)]
        for mats, y, _, npos in matrices(task, donor, ARMS, True):
            nneg = len(y) - npos
            weights.append(np.where(y, 0.5 / npos, 0.5 / nneg))
            labels.append(y)
            for m in ARMS:
                x[m].append(mats[m])
        if (j + 1) % 100 == 0:
            print(f"Training features {j + 1}/{len(train)}", flush=True)
    y, w = np.concatenate(labels), np.concatenate(weights)
    w *= len(w) / w.sum()
    models = {}
    for mode in ARMS:
        matrix = np.concatenate(x.pop(mode))
        model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=31, learning_rate=0.08,
                    l2_regularization=1.0, early_stopping=False, categorical_features=CAT_COLS,
                    random_state=713)
        with threadpool_limits(limits=2):
            model.fit(matrix, y, sample_weight=w)
        models[mode] = model
        print(f"Fitted {mode}, rows={len(y)}", flush=True)
    return models, {"trainingRows": len(y), "trainingPositiveRows": int(y.sum()), "trainingSteps": len(labels)}


def evaluate(directory, splits, donors, models):
    out = []
    for split in ("within", "unseen"):
        for j, r in enumerate(splits[split]):
            task = load_task(directory, r["key"])
            donor = donors[choose_donor(r, splits["train"])]
            steps = list(matrices(task, donor, ARMS, False))
            subsets = [step for step in steps if step[0]["full"] is not None]
            scores = {}
            with threadpool_limits(limits=2):
                for train, test in CONDITIONS:
                    key = train + "/" + test
                    if subsets:
                        merged = np.concatenate([m[test] for m, _, _, _ in subsets])
                        scores[key] = iter(np.split(models[train].predict_proba(merged)[:, 1],
                                                     np.cumsum([len(s[1]) for s in subsets])[:-1]))
                    else:
                        scores[key] = iter(())
            counts = {k: Counter() for k in scores}
            for step_index, (mats, y, _, _) in enumerate(steps):
                for name, c in counts.items():
                    c["steps"] += 1
                    c["covered"] += bool(np.any(y))
                    c["uniformTop1Expectation"] += float(np.mean(y)) if len(y) else 0
                    c["candidates"] += len(y)
                    if len(y):
                        values = next(scores[name])
                        order = np.argsort(-values, kind="stable")
                        c["top1"] += int(y[order[0]])
                        c["top5"] += int(y[order[:5]].any())
                        c["reciprocalRank"] += next((1 / (i+1) for i in np.flatnonzero(y[order])), 0)
                        if step_index >= 2:
                            c["crossBoundaryTop1"] += int(y[order[0]])
                    c["crossBoundarySteps"] += step_index >= 2
            out.append({"task": r["key"], "site": digest(r["site"]), "split": split,
                        "missingDomCandidates": sum(s["missing_nodes"] for s in task["steps"]),
                        "annotationMissingSteps": sum(not s["p"] for s in task["steps"]),
                        "positiveNotInDom": sum(not s["c"][i][0] for s in task["steps"] for i in s["p"]),
                        "conditions": {k: dict(c) for k, c in counts.items()}})
            if (j + 1) % 50 == 0:
                print(f"Scored {split} {j + 1}/{len(splits[split])}", flush=True)
    return out


def analyze(rows):
    result = {}
    for split in ("within", "unseen"):
        sample = [r for r in rows if r["split"] == split]
        names = list(sample[0]["conditions"])
        conditions = {}
        for name in names:
            scores = [r["conditions"][name] for r in sample]
            conditions[name] = {}
            for metric in ("top1", "top5", "reciprocalRank"):
                conditions[name][metric] = float(np.mean([s.get(metric, 0) / s["steps"] for s in scores]))
            beyond = [s for s in scores if s["crossBoundarySteps"]]
            conditions[name]["top1AfterFirstBoundary"] = (float(np.mean(
                [s.get("crossBoundaryTop1", 0) / s["crossBoundarySteps"] for s in beyond])) if beyond else None)
        def diff(a, b):
            grouped = defaultdict(list)
            for r in sample:
                group = r["task"] if split == "within" else r["site"]
                c = r["conditions"]
                grouped[group].append((c[a].get("top1", 0) - c[b].get("top1", 0)) / c[a]["steps"])
            sums = np.asarray([np.sum(v) for v in grouped.values()])
            weights = np.asarray([len(v) for v in grouped.values()])
            randomizer = np.random.default_rng(1913)
            idx = randomizer.integers(len(sums), size=(10000, len(sums)))
            bounds = np.quantile(sums[idx].sum(axis=1) / weights[idx].sum(axis=1), [0.025, 0.975])
            return {"difference": float(sums.sum() / weights.sum()), "percentile95": bounds.tolist()}
        base = [r["conditions"][names[0]] for r in sample]
        result[split] = {"tasks": len(sample), "sites": len({r['site'] for r in sample}),
            "steps": sum(s["steps"] for s in base), "covered": sum(s["covered"] for s in base),
            "candidateRows": sum(s["candidates"] for s in base), "conditions": conditions,
            "uniformRandomTop1": float(np.mean([s["uniformTop1Expectation"] / s["steps"] for s in base])),
            "coverageTaskAverage": float(np.mean([s["covered"] / s["steps"] for s in base])),
            "missingDomCandidates": sum(r["missingDomCandidates"] for r in sample),
            "positiveNotInDom": sum(r["positiveNotInDom"] for r in sample),
            "annotationMissingSteps": sum(r["annotationMissingSteps"] for r in sample),
            "contrasts": {f"{a} minus {b}": diff(a,b) for a,b in [
                ("full/full", "local/local"), ("full/full", "local/full"), ("full/local", "local/local"),
                ("full/full", "wrong/wrong"), ("full/full", "none/none")]}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    directory, splits, spec = frozen_inputs()
    lock = ROOT / "design.lock.json"
    if args.lock:
        if lock.exists():
            assert json.loads(lock.read_text()) == spec
        else:
            lock.write_text(json.dumps(spec, indent=2) + "\n")
        print("Locked", {k:len(v) for k,v in splits.items()})
    else:
        assert json.loads(lock.read_text()) == spec, "Design or selection changed after lock"
        donors = read_histories(directory, splits["train"])
        models, train = train_models(directory, splits["train"], donors)
        rows = evaluate(directory, splits, donors, models)
        report = {"designSha256": digest(lock.read_text()), **train, "evaluation": analyze(rows)}
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results/summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (ROOT / "results/task-scores.jsonl.gz").write_bytes(gzip.compress(
            ("\n".join(json.dumps(row, separators=(",",":")) for row in rows) + "\n").encode(), mtime=0))
        print(json.dumps(report, indent=2))
