"""Fit on the locked 630 train tasks, score history retention on official test splits."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import study as original
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from fetch_official import ARCHIVE_SHA256, DIRECTORY, SPLITS
from prepare import ROOT, digest

MODES = ("full", "fragment", "last2", "last4", "semantic", "structure")
CONTRASTS = (("full", "fragment"), ("full", "last2"), ("full", "last4"),
             ("last2", "fragment"), ("last4", "fragment"), ("semantic", "structure"))


def windows(events, index):
    prefix = events[:index]
    return {"full": prefix, "fragment": prefix[index - index % 2:], "last2": prefix[-2:],
            "last4": prefix[-4:], "semantic": prefix, "structure": [[op,role,""] for op,role,_ in prefix]}


def structural_context(events):
    ops = [original.cat(v[0], original.OPS) for v in events]
    roles = [original.cat(v[1], original.ROLES) for v in events]
    operation_counts = [ops.count(i + 1) for i in range(len(original.OPS))]
    past = []
    for i in range(1, 5):
        past += [ops[-i], roles[-i]] if i <= len(ops) else [0, 0]
    return past + operation_counts, roles


def structural_candidate(context, candidate_role):
    features, roles = context
    ages = [i for i, role in enumerate(reversed(roles)) if role == candidate_role and role != 0]
    return features + [len(ages), min(ages, default=-1)]


def matrix_steps(task, training, modes=MODES):
    query = original.tokenize(task["goal"])
    target_tokens = set(query)
    for index, step in enumerate(task["steps"]):
        annotations = set(step["p"])
        visible = [i for i, candidate in enumerate(step["c"]) if candidate[0]]
        y = np.asarray([i in annotations for i in visible], dtype=np.uint8)
        npos = int(y.sum())
        if training and (not npos or npos == len(y)):
            continue
        static = [original.fields(step["c"][i], target_tokens, query, index) for i in visible]
        keep = list(range(len(static)))
        if training:
            negatives = [i for i in keep if not y[i]]
            uniform = set(negatives[:16])
            hard = sorted((i for i in negatives if i not in uniform), key=lambda i:-len(static[i][2]))[:16]
            keep = sorted(set(np.flatnonzero(y)) | uniform | set(hard))
        histories = windows(task["history"], index)
        rich = structural_context(histories["full"])
        mats = {}
        costs = {}
        for m in modes:
            events = histories[m]
            serialized = [[op, role] for op,role,_ in events] if m == "structure" else events
            costs[m] = len(json.dumps(serialized, ensure_ascii=False, separators=(",", ":")).encode())
            if not static:
                mats[m] = None
                continue
            ctx = original.event_context(events, target_tokens)
            rows = []
            for i in keep:
                base, tokens, matched = static[i]
                values = base + original.history_features(tokens, matched, ctx, base[3])
                if m in ("semantic", "structure"):
                    values += structural_candidate(rich, base[3])
                rows.append(values)
            mats[m] = np.asarray(rows, dtype=np.float32)
        yield mats, y[keep], costs


def fit_all(directory, train):
    xs = {m: [] for m in MODES}
    labels, weights = [], []
    for idx, rec in enumerate(train):
        for mats, y, _ in matrix_steps(original.load_task(directory, rec["key"]), True):
            npos = int(y.sum())
            labels.append(y)
            weights.append(np.where(y, 0.5 / npos, 0.5 / (len(y) - npos)))
            for mode, matrix in mats.items():
                xs[mode].append(matrix)
        if (idx+1) % 100 == 0:
            print("Training records",idx+1,flush=True)
    y, w = np.concatenate(labels), np.concatenate(weights)
    w *= len(w)/w.sum()
    metrics = {"rows":len(y),"positives":int(y.sum()),"steps":len(labels)}
    prior = json.loads((ROOT / "results/summary.json").read_text())
    assert metrics == {"rows":prior["trainingRows"],"positives":prior["trainingPositiveRows"],"steps":prior["trainingSteps"]}
    models = {}
    for m in MODES:
        x = np.concatenate(xs.pop(m))
        model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=31, learning_rate=0.08,
                   l2_regularization=1.0, early_stopping=False, categorical_features=original.CAT_COLS,
                   random_state=713)
        with threadpool_limits(limits=2):
            model.fit(x, y, sample_weight=w)
        models[m] = model
        print(f"Fitted {m} ({x.shape[0]} candidate rows; {x.shape[1]} features)",flush=True)
    return models, metrics


def seen_index(records):
    return ({r["key"] for r in records}, {r["goal"] for r in records},
            {a for r in records for a in r["actions"]})


def collides(row, index):
    return row["key"] in index[0] or row["goal"] in index[1] or bool(index[2].intersection(row["actions"]))


def lock_inputs():
    train_dir, prior_splits, parent_spec = original.frozen_inputs()
    assert json.loads((ROOT / "design.lock.json").read_text()) == parent_spec
    official_dir = DIRECTORY / (DIRECTORY / "prepared").read_text()
    expected = digest((HERE / "fetch_official.py").read_text() + (ROOT / "prepare.py").read_text() + ARCHIVE_SHA256)
    assert official_dir.name == expected[:16]
    members = json.loads((official_dir / "manifest.json").read_text())
    previous = [r for rows in prior_splits.values() for r in rows]
    indexes = {name: seen_index(rows) for name, rows in (("fit", prior_splits["train"]),
               ("previousEvaluation", prior_splits["within"] + prior_splits["unseen"]))}
    prior = seen_index(previous)
    official = (set(), set(), set())
    annotated = []
    for row in sorted(members, key=lambda r: digest("official-dedup/" + r["key"])):
        tags = [k for k, index in indexes.items() if collides(row, index)]
        if collides(row, official):
            tags.append("earlierOfficialMember")
        annotated.append({**row, "overlap":tags})
        official[0].add(row["key"])
        official[1].add(row["goal"])
        official[2].update(row["actions"])
        assert collides(row, prior) == bool(set(tags) & set(indexes))
    annotated.sort(key=lambda r:(r["split"],r["key"]))
    spec = {"sourceRevision": parent_spec["sourceRevision"], "testArchiveSha256": ARCHIVE_SHA256,
            "parentLockSha256":digest((ROOT / "design.lock.json").read_text()),
            "fitCount":len(prior_splits["train"]), "modes":MODES,
            "hashes": {p:digest((HERE / p).read_text()) for p in
                       ("fetch_official.py","experiment.py","design.md")},
            "officialSplits": {s: [r["key"] for r in annotated if r["split"]==s] for s in SPLITS},
            "overlapFlags": {r["key"]: r["overlap"] for r in annotated if r["overlap"]}}
    return train_dir, official_dir, prior_splits["train"], annotated, spec


def evaluate(directory, rows, models):
    task_rows, costs = [], defaultdict(lambda:defaultdict(list))
    for j, rec in enumerate(rows):
        task = original.load_task(directory, rec["key"])
        steps = list(matrix_steps(task, False))
        valid = [s for s in steps if len(s[1])]
        counts = {}
        for m in MODES:
            c = Counter()
            if valid:
                with threadpool_limits(limits=2):
                    pred = models[m].predict_proba(np.concatenate([s[0][m] for s in valid]))[:,1]
                parts = iter(np.split(pred, np.cumsum([len(s[1]) for s in valid])[:-1]))
            for i, (_, y, size) in enumerate(steps):
                c["steps"] += 1
                c["after2"] += i>=2
                c["after4"] += i>=4
                c["bytes"] += size[m]
                costs[rec["split"]][m].append(size[m])
                c["covered"] += bool(np.any(y))
                c["candidates"] += len(y)
                if len(y):
                    order = np.argsort(-next(parts), kind="stable")
                    hit = int(y[order[0]])
                    c["correct"] += hit
                    c["correctAfter2"] += hit * (i>=2)
                    c["correctAfter4"] += hit * (i>=4)
                    c["top5"] += bool(np.any(y[order[:5]]))
                    c["rr"] += next((1/(n+1) for n in np.flatnonzero(y[order])),0)
                    c["random"] += float(np.mean(y))
            counts[m] = dict(c)
        task_rows.append({"task":rec["key"],"split":rec["split"],"site":digest(rec["site"]),
                          "domain":digest(rec["domain"]),"overlap":rec["overlap"],"counts":counts})
        if (j+1) % 100==0:
            print(f"Scored {j+1}/{len(rows)} official tasks",flush=True)
    return task_rows,costs


def pct(records, mode, key, denom="steps"):
    return float(np.mean([r["counts"][mode].get(key, 0)/r["counts"][mode][denom] for r in records
                          if r["counts"][mode].get(denom, 0)]))


def contrast(rows, left, right, cluster):
    groups = defaultdict(list)
    for r in rows:
        a, b = r["counts"][left],r["counts"][right]
        groups[r[cluster]].append((a.get("correct",0)-b.get("correct",0))/a["steps"])
    sums = np.array([sum(g) for g in groups.values()])
    lengths = np.array([len(g) for g in groups.values()])
    bounds = None
    if len(groups) > 1:
        ids = np.random.default_rng(1913).integers(len(groups),size=(10000,len(groups)))
        diffs = sums[ids].sum(axis=1) / lengths[ids].sum(axis=1)
        bounds = np.quantile(diffs,[0.025,0.975]).tolist()
    return {"difference":float(sums.sum()/lengths.sum()), "interval95":bounds,
            "clusters":len(groups),"cluster":cluster}


def analyze(rows, payloads):
    report={}
    for split,n in SPLITS.items():
        part=[r for r in rows if r["split"]==split]
        assert len(part)==n
        fresh=[r for r in part if not r["overlap"]]
        cluster={"test_task":"task","test_website":"site","test_domain":"domain"}[split]
        modes = {}
        for m in MODES:
            sizes = np.array(payloads[split][m])
            modes[m] = {"top1":pct(part,m,"correct"),"top5":pct(part,m,"top5"),"mrr":pct(part,m,"rr"),
                "after2Top1":pct(part,m,"correctAfter2","after2"),"after4Top1":pct(part,m,"correctAfter4","after4"),
                "bytes":{"mean":float(sizes.mean()),"median":float(np.median(sizes)),"p90":float(np.quantile(sizes,0.9))}}
        report[split]={"tasks":n,"steps":sum(r["counts"]["full"]["steps"] for r in part),
            "sites":len({r['site'] for r in part}),"domains":len({r['domain'] for r in part}),
            "covered":sum(r["counts"]["full"].get("covered",0) for r in part),
            "candidateRows":sum(r["counts"]["full"]["candidates"] for r in part),"uniformTop1":pct(part,"full","random"),
            "freshTasks":len(fresh),"overlaps":dict(Counter(t for r in part for t in r["overlap"])),
            "modes":modes,"contrasts":{a+" minus "+b:contrast(part,a,b,cluster) for a,b in CONTRASTS},
            "freshPrimary":contrast(fresh,"full","fragment",cluster)}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--lock",action="store_true")
    args=p.parse_args()
    train_dir,official_dir,train,rows,spec=lock_inputs()
    lock=HERE/"design.lock.json"
    text=json.dumps(spec,indent=2)+"\n"
    if args.lock:
        if lock.exists():
            assert lock.read_text()==text
        else:
            lock.write_text(text)
        print("Locked",len(train),"training,",len(rows),"official evaluation records.",flush=True)
    else:
        assert lock.read_text()==text,"Official study changed after lock"
        models, metrics=fit_all(train_dir,train)
        task_rows,bytes_by_split=evaluate(official_dir,rows,models)
        report={"lockSha256":digest(text),"training":metrics,"results":analyze(task_rows,bytes_by_split)}
        out=HERE/"results"
        out.mkdir(exist_ok=True)
        (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        (out/"task-scores.jsonl.gz").write_bytes(gzip.compress(
            ("\n".join(json.dumps(r,separators=(",",":")) for r in task_rows)+"\n").encode(),mtime=0))
        print(json.dumps(report,indent=2))
