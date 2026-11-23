"""Compare supervised training volume and history exposure on Mind2Web."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "official-context"))
import experiment as official
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

SIZES = (158, 315, 630)
DRAWS = (7, 17, 27)
MODES = ("full", "fragment")
RESAMPLES = 10000


def digest(data):
    return sha256(data).hexdigest()


def cohorts(train):
    keys = [r["key"] for r in train]
    if len(keys) != 630 or len(set(keys)) != 630:
        raise ValueError("Expected the original 630 different training tasks")
    sets = {}
    for draw in DRAWS:
        order = sorted(keys, key=lambda k: digest(f"volume-v1/{draw}/{k}".encode()))
        for size in SIZES:
            if size == 630 and draw != DRAWS[0]:
                continue
            key = group(size, draw)
            selected = set(order[:size])
            sets[key] = [k for k in keys if k in selected]
    return sets


def group(size, draw):
    return "all-630" if size == 630 else f"draw-{draw}-{size}"


def condition(size, draw, train, deploy):
    return f"{group(size,draw)}/{train}/{deploy}"


def lock_inputs():
    training_directory, official_directory, train, records, spec = official.lock_inputs()
    official_lock = official.HERE / "design.lock.json"
    if official_lock.read_text() != json.dumps(spec, indent=2) + "\n":
        raise ValueError("Official study lock mismatch")
    test = [r for r in records if r["split"] == "test_website"]
    sites = {r["site"] for r in train}
    fresh = [r["key"] for r in test if not r["overlap"] and r["site"] not in sites]
    if not fresh or len(test) != 177:
        raise ValueError("Expected published cross-website cohort")
    sets = cohorts(train)
    design = {"officialLockSha256": digest(official_lock.read_bytes()),
              "sourcesSha256": {p: digest((HERE / p).read_bytes()) for p in ("volume.py","design.md")},
              "trainMembershipsSha256": {k: digest(json.dumps(v,separators=(",",":")).encode()) for k,v in sets.items()},
              "officialTasks": len(test), "freshTasks": len(fresh), "freshWebsites": len({r["site"] for r in test if r["key"] in fresh}),
              "freshSelectionSha256": digest(json.dumps(fresh,separators=(",",":")).encode()),
              "numericalThreads": 1, "boostingIterations":75, "modelSeed":713, "sizes":list(SIZES), "subsetSalts":list(DRAWS)}
    return training_directory, official_directory, train, test, sets, set(fresh), design


def training_arrays(directory, train):
    data = {}
    for j,r in enumerate(train,1):
        steps = list(official.matrix_steps(official.original.load_task(directory,r["key"]), True, MODES))
        if steps:
            labels = [s[1] for s in steps]
            weights = [np.where(y, 0.5/int(y.sum()), 0.5/(len(y)-int(y.sum()))) for y in labels]
            data[r["key"]] = ({m:np.concatenate([s[0][m] for s in steps]) for m in MODES},
                              np.concatenate(labels),np.concatenate(weights),len(steps))
        if j % 150 == 0:
            print(f"Prepared matched labels for {j}/{len(train)} tasks",flush=True)
    return data


def fits_for(data, sets, train):
    models, volumes = {}, {}
    by_key = {r["key"]:r for r in train}
    for name, keys in sets.items():
        examples = [data[k] for k in keys if k in data]
        y = np.concatenate([e[1] for e in examples])
        w = np.concatenate([e[2] for e in examples])
        w *= len(w) / w.sum()
        volumes[name] = {"tasks":len(keys),"tasksWithLabels":len(examples),"websites":len({by_key[k]["site"] for k in keys}),
                         "rawAnnotatedSteps":sum(len(by_key[k]["actions"]) for k in keys), "supervisedSteps":sum(e[3] for e in examples),
                         "positiveCandidateRows":int(y.sum()), "candidateRows":len(y)}
        for mode in MODES:
            x = np.concatenate([e[0][mode] for e in examples])
            model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=31, learning_rate=.08,
                        l2_regularization=1.0, early_stopping=False, categorical_features=official.original.CAT_COLS,
                        random_state=713)
            with threadpool_limits(limits=1):
                model.fit(x, y, sample_weight=w)
            models[f"{name}/{mode}"] = model
            print(f"Fit {name}/{mode} on {len(examples)} tasks, {len(y)} candidate rows",flush=True)
    return models, volumes


def score(directory, test, models, fresh):
    results = []
    for i,r in enumerate(test,1):
        task = official.original.load_task(directory, r["key"])
        steps = list(official.matrix_steps(task, False, MODES))
        valid = [s for s in steps if len(s[1])]
        counts = {}
        for mode in MODES:
            if valid:
                x = np.concatenate([s[0][mode] for s in valid]); cuts = np.cumsum([len(s[1]) for s in valid])[:-1]
            for key, model in models.items():
                hit = 0
                if valid:
                    with threadpool_limits(limits=1):
                        probs = model.predict_proba(x)[:,1]
                    # np.argmax chooses the same first index as the original stable sort.
                    hit = sum(int(step[1][np.argmax(p)]) for step,p in zip(valid,np.split(probs,cuts)))
                counts[f"{key}/{mode}"] = hit
        results.append({"task":r["key"],"site":digest(r["site"].encode()), "fresh":r["key"] in fresh,
                        "steps":len(steps),"candidateRows":sum(len(s[1]) for s in steps),
                        "coveredSteps":sum(bool(np.any(s[1])) for s in steps),"correct":counts})
        if i % 30 == 0:
            print(f"Scored all fits on {i}/{len(test)} official tasks",flush=True)
    return results


def paired(rows, left, right):
    sites = defaultdict(list)
    for r in rows:
        sites[r["site"]].append((r["correct"][left] - r["correct"][right]) / r["steps"])
    sums = np.asarray([sum(v) for v in sites.values()])
    weights = np.asarray([len(v) for v in sites.values()])
    rng = np.random.default_rng(1913)
    indices = rng.integers(0,len(sums),size=(RESAMPLES,len(sums)))
    dist = sums[indices].sum(axis=1)/weights[indices].sum(axis=1)
    lo,hi = np.quantile(dist,[.025,.975])
    return {"left":left, "right":right, "difference":float(sums.sum()/weights.sum()),
            "pairedWebsitePercentile95":[float(lo),float(hi)], "tasks":len(rows),"websites":len(sites)}


def summary_for(rows):
    curves = {k:float(np.mean([r["correct"][k] / r["steps"] for r in rows])) for k in rows[0]["correct"]}
    compares = {}
    for draw in DRAWS:
        c = lambda n,t,e: condition(n,draw,t,e)
        contrasts = {
            "630fragmentMinus315fullSharedFull":(c(630,"fragment","full"), c(315,"full","full")),
            "630fragmentMinus315fullMatchingDeployments":(c(630,"fragment","fragment"), c(315,"full","full")),
            "315fragmentMinus158fullSharedFull":(c(315,"fragment","full"), c(158,"full","full")),
        }
        for n in SIZES:
            contrasts[f"equal{n}FullMinusFragmentSharedFull"] = c(n,"full","full"),c(n,"fragment","full")
        for mode in MODES:
            for small, large in zip(SIZES,SIZES[1:]):
                contrasts[f"{mode}{large}Minus{small}SharedFull"] = c(large,mode,"full"),c(small,mode,"full")
        compares[str(draw)] = {k:paired(rows,*pair) for k,pair in contrasts.items()}
    return {"tasks":len(rows), "websites":len({r["site"] for r in rows}), "testSteps":sum(r["steps"] for r in rows),
            "testCandidates":sum(r["candidateRows"] for r in rows), "noPositiveSteps":sum(r["steps"]-r["coveredSteps"] for r in rows),
            "taskAverageTopOne":curves, "comparisons":compares}


def main(mode):
    train_dir,test_dir,train,test,sets,fresh,spec = lock_inputs()
    path = HERE / "design.lock.json"
    body = json.dumps(spec,indent=2) + "\n"
    if mode == "lock":
        if path.exists() and path.read_text()!=body:
            raise ValueError("Existing lock differs")
        path.write_text(body)
        print(f"Locked {len(sets)} nested draws ({len(sets)*2} distinct fits), {len(fresh)} fresh tests")
        return
    if path.read_text()!=body:
        raise ValueError("Locked volume experiment has changed")
    data = training_arrays(train_dir,train)
    models, volumes = fits_for(data,sets,train)
    del data
    rows = score(test_dir,test,models,fresh)
    assert len({r["task"] for r in rows}) == len(rows) == 177
    results = {"designLockSha256":digest(path.read_bytes()), "training":volumes,
               "fresh":summary_for([r for r in rows if r["fresh"]]), "allOfficial":summary_for(rows)}
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    raw = ("\n".join(json.dumps(r,separators=(",",":")) for r in rows)+"\n").encode()
    (results_dir/"task-scores.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    print(json.dumps(results["fresh"]["comparisons"]["7"]["630fragmentMinus315fullSharedFull"],indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("lock","run"))
    main(parser.parse_args().mode)
