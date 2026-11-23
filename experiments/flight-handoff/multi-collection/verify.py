"""Verify the public flight results independently, optionally auditing every local native trace."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
from reprlib import repr as short_repr


HERE = Path(__file__).resolve().parent
LOCK = HERE / "design.lock.json"
RESULT = HERE.parent / "results/qwen-flight-multi-collection"
LOCK_SHA = "768345cf710bddbd928675d8fad028476549bfd4599e21a5672af4197ef8eb01"
CORPORA = ("a", "b", "c")
SEEDS = (7, 17, 27)
ARMS = ("whole", "relay")
STOPS = {"submitted", "repeated-no-op", "action-budget", "invalid-action", "ui-action-timeout",
         "environment-ended-during-decision", "environment-ended-during-action"}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def match(actual, expected, where):
    if isinstance(expected, float):
        ok = isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10)
    else:
        ok = actual == expected
    if not ok:
        raise ValueError(f"{where}: {short_repr(actual)} != {short_repr(expected)}")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def official_goal(goal):
    return digest(compact(sorted(goal.items())))


def binomial_tail_below(k, n, p):
    """Evaluate P(X<=k) by scaling all probabilities to their mode."""
    mode = int((n + 1) * p)
    mode = min(n, mode)
    all_mass = 1.0
    left_mass = float(mode <= k)
    ratio = 1.0
    for x in range(mode, 0, -1):
        ratio *= x / (n - x + 1) * ((1 - p) / p)
        all_mass += ratio
        if x - 1 <= k:
            left_mass += ratio
    ratio = 1.0
    for x in range(mode, n):
        ratio *= (n - x) / (x + 1) * (p / (1 - p))
        all_mass += ratio
        if x + 1 <= k:
            left_mass += ratio
    return left_mass / all_mass


@lru_cache(maxsize=None)
def upper(k, n, tail):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        p = (lo + hi) / 2
        if binomial_tail_below(k, n, p) < tail:
            hi = p
        else:
            lo = p
    return (lo + hi) / 2


def lower_diff(gains, losses, n, tail):
    return 1 - upper(n-gains, n, tail) - upper(losses, n, tail)


def paired_table(whole, relay, trips):
    # Define cells independently through set membership of successful trips.
    both = len(whole & relay)
    n = len(trips)
    return {"cases":n, "wholeExact":len(whole), "relayExact":len(relay), "both":both,
            "wholeOnly":len(whole-relay), "relayOnly":len(relay-whole), "neither":len(set(trips)-(whole|relay)),
            "relayMinusWhole":(len(relay)-len(whole))/n}


def archived_intervals(pair):
    n, g, l = (pair[k] for k in ("cases","relayOnly","wholeOnly"))
    one = lower_diff(g,l,n,.05/6)
    low, high = lower_diff(g,l,n,.05/12), -lower_diff(l,g,n,.05/12)
    return {"simultaneousOneSidedLower95":one, "passesPrespecifiedOneSidedNI":one > -.10,
            "simultaneousTwoSided95":[low,high], "twoSidedMarginClassification":
            "loss-within-margin" if low > -.10 else "loss-exceeds-margin" if high < -.10 else "unresolved"}


def intervals(deltas, draws=10000):
    """Two resamples, independent of the production implementation and its imports."""
    keys = sorted(deltas)
    n = len(deltas[keys[0]])
    k = len(keys)
    all_trip_sums = list(map(sum,zip(*(deltas[key] for key in keys))))
    conditional, crossed = [], []
    rng1, rng2 = Random(34729), Random(62147)
    for _ in range(draws):
        case_sample = rng1.choices(range(n), k=n)
        conditional.append(sum(all_trip_sums[i] for i in case_sample)/(n*k))
        shared = rng2.choices(range(n), k=n)
        selected = []
        for corpus in rng2.choices(CORPORA, k=len(CORPORA)):
            selected.extend((corpus,seed) for seed in rng2.choices(SEEDS,k=len(SEEDS)))
        sampled_total = 0
        for key, count in Counter(selected).items():
            vector = deltas[key]
            sampled_total += count*sum(vector[i] for i in shared)
        crossed.append(sampled_total/(n*k))
    quantiles = (math.ceil(.025*draws)-1, math.ceil(.975*draws)-1)
    return [[sorted(values)[i] for i in quantiles] for values in (conditional,crossed)]


def check_policy(rows, claimed, name):
    rows = list(rows)
    exact = sum(row["exact"] for row in rows)
    total = len(rows)
    check = {"cases":total, "exact":exact, "exactRate":exact/total,
             "ends":dict(Counter(row["end"] for row in rows)),
             "totalDecisions":sum(row["decisions"] for row in rows),
             "episodeTimeouts":sum(row["episodeTimedOut"] for row in rows),
             "meanRewardWithUnfinishedMinusOne":
                 sum(-1 if row["rawReward"] is None else row["rawReward"] for row in rows)/total}
    for field, value in check.items():
        match(claimed[field], value, f"{name}/{field}")


def public_scores(dest, report, design):
    trips = [i for i,_ in design["evaluation"]]
    main = trips[:375]
    ids = set(trips)
    require(len(ids)==1325, "Unique locked evaluation trip IDs")
    goal_hashes = design["priorGoalHashes"] + [h for pairs in design["training"].values() for _,h in pairs]
    goal_hashes.extend(h for _,h in design["evaluation"])
    require(len(goal_hashes) == len(set(goal_hashes)), "Previous, training and test goal hash collision")
    controls = ["base"] + [f"archived-{arm}-{s}" for arm in ARMS for s in SEEDS]
    fresh = [f"{c}-{arm}-{s}" for c in CORPORA for arm in ARMS for s in SEEDS]
    rows = defaultdict(dict)
    with gzip.open(dest / "scores.jsonl.gz", "rt") as file:
        for line in file:
            row = json.loads(line)
            require(set(row)=={"policy","trip","exact","end","rawReward","episodeTimedOut","decisions"},
                    "Unexpected columns in the public score file")
            policy, trip = row["policy"], row["trip"]
            require(policy in controls+fresh and trip not in rows[policy], "Unexpected or duplicate score")
            reward = row["rawReward"]
            require(reward is None or (type(reward) in (int,float) and -1<=reward<=1), "Native reward range")
            require(row["end"] in STOPS and (row["end"]!="submitted" or reward is not None),"Native terminal reason")
            require(type(row["episodeTimedOut"]) is bool and type(row["exact"]) is bool, "Native score flags")
            match(row["exact"], row["end"]=="submitted" and reward==1 and not row["episodeTimedOut"], "exact")
            require(not row["episodeTimedOut"] or reward==-1, "Native expiry receives -1")
            require(type(row["decisions"]) is int and 1<=row["decisions"]<=12, "Decision budget")
            rows[policy][trip] = row
    match(set(rows),set(controls+fresh),"policy membership")
    for p in controls+fresh:
        match(set(rows[p]),ids if p in controls else set(main),f"{p}/cohort")
        check_policy(rows[p].values(),report["perPolicy"][p],p)
    for p in controls:
        check_policy((rows[p][i] for i in main),report["archivedOnSame375"][p],p+"/panel")
    match(sum(map(len,rows.values())),16025,"independent episode count")
    match(report["evaluationEpisodes"],16025,"published episode count")
    match(report["uniqueTrips"],1325,"published unique test cases")
    return rows,trips,main


def compare(rows, trips, panel, report):
    deltas = {}
    rates = Counter()
    archived_pass = []
    for c in (*CORPORA,"archived"):
        sample = trips if c=="archived" else panel
        sums = Counter()
        for s in SEEDS:
            success = [{i for i in sample if rows[f"{c}-{arm}-{s}"][i]["exact"]} for arm in ARMS]
            table = paired_table(*success,sample)
            if c=="archived":
                claim = report["archived1325Pairs"][str(s)]
                bounds = archived_intervals(table)
                for key, value in bounds.items():
                    if isinstance(value,list):
                        for j,z in enumerate(value):
                            match(claim[key][j],z,f"{c}/{s}/{key}/{j}")
                    else:
                        match(claim[key],value,f"{c}/{s}/{key}")
                archived_pass.append(bounds["passesPrespecifiedOneSidedNI"])
            else:
                claim = report["perNewCorpus"][c]["matchedSeeds"][str(s)]
                sums["whole"] += len(success[0])
                sums["relay"] += len(success[1])
                deltas[c,s] = [int(i in success[1])-int(i in success[0]) for i in panel]
            for key,value in table.items():
                match(claim[key],value,f"{c}/{s}/{key}")
        if c in CORPORA:
            for arm in ARMS:
                rate = sums[arm]/(3*len(panel))
                rates[arm] += sums[arm]
                match(report["perNewCorpus"][c][arm+"Rate"],rate,f"{c}/{arm} rate")
            match(report["perNewCorpus"][c]["relayMinusWhole"],(sums["relay"]-sums["whole"])/(3*len(panel)),c)
    match(report["archivedAllThreePassOneSidedNI"],all(archived_pass),"family noninferiority")
    for arm in ARMS:
        match(report["primary"][arm+"Rate"],rates[arm]/(9*len(panel)),f"{arm} primary")
    match(report["primary"]["relayMinusWhole"], (rates["relay"]-rates["whole"])/(9*len(panel)), "primary effect")
    for key,pair in zip(("conditionalPairedTripPercentile95","descriptiveCorpusFitTripPercentile95"),intervals(deltas)):
        for i,num in enumerate(pair):
            match(report["primary"][key][i],num,key)


def audit_steps(row, width):
    ordered = sorted(row["segments"],key=lambda segment: segment["index"])
    steps = []
    state = None
    for i, seg in enumerate(ordered):
        require(seg["index"]==i and seg["tripId"]==str(row["seed"]) and seg["goal"]==row["goal"], "Segment IDs")
        require(1<=len(seg["steps"])<=width and (i==len(ordered)-1 or len(seg["steps"])==width),"Real handoff width")
        require(i==0 or seg["entry"]==state, "Broken handoff state")
        state = seg["entry"]
        for step in seg["steps"]:
            match(step["observation"],state,"native pre-action state")
            steps.append(step)
            state = step["after"]
        match(seg["exit"],state,"native exit state")
    require(len(steps)<=len(row["decisions"])<=len(steps)+1,"Recorded action/decision ledger")
    history = []
    for index, dec in enumerate(row["decisions"]):
        lo = (index//width)*width
        match(dec["session"],index//width,"contributor index")
        match(dec["history"],history[lo:],"observed contributor history")
        if index<len(steps):
            match((dec["action"],dec["observation"]),(steps[index]["action"],steps[index]["observation"]),"executed proposal")
            history.append(dec["action"])
    if row["end"]=="submitted":
        require(steps and steps[-1]["action"]=="submit" and row["rawReward"] is not None,"Explicit native submit")
    return steps


def raw_scoring(root, rows, design):
    frozen = dict(design["evaluation"])
    for policy, scores in rows.items():
        seen = set()
        for packet_path in sorted((root/"evaluation"/policy).glob("*.json")):
            packet = read(packet_path)
            group = packet["group"]
            match([t["seed"] for t in packet["traces"]],[i for i,_ in group],"raw packet membership")
            require(1<=len(group)<=4 and packet_path.stem==str(group[0][0]),"packet file")
            for (trip,h), trace in zip(group, packet["traces"]):
                require(trip not in seen and trip in scores, "duplicate or unexpected raw case")
                match(official_goal(trace["goal"]),h,"browser trip hash")
                match(h,frozen[trip],"frozen trip identity")
                audit_steps(trace,12)
                for field in ("end","rawReward","episodeTimedOut"):
                    match(trace[field],scores[trip][field],f"{policy}/{trip}/{field}")
                match(len(trace["decisions"]),scores[trip]["decisions"],"native proposal count")
                seen.add(trip)
        match(seen,set(scores),f"{policy} local packet coverage")


def raw_collection(root, design, report):
    for c in CORPORA:
        training = read(root/f"training-{c}.json")
        by_trip = {r["seed"]:r for r in report["collection"][c]["byTrip"]}
        match(set(by_trip),{i for i,_ in design["training"][c]},"teacher intentions")
        for arm in ARMS:
            folder = root/"collection"/c/arm
            all_labels, actions, ends = [], Counter(), Counter()
            exact = decisions = checkpoints = sessions = deadlines = 0
            for trip,h in design["training"][c]:
                source = (folder/"traces"/f"{trip}.json").read_bytes()
                trace = json.loads(source)
                replay = read(folder/"replay"/f"{trip}.json")
                # Strip pretty-print whitespace outside strings, retaining the
                # original JavaScript numeric spellings for the recorded digest.
                minified = re.sub(rb'("(?:\\.|[^"\\])*")|\s+',lambda m:m[1] or b"",source)
                match(digest(minified),replay["traceSha256"],"original teacher trace authenticated by replay")
                match(official_goal(trace["goal"]),h,"teacher trip")
                steps = audit_steps(trace,2 if arm=="relay" else 12)
                match(replay["seed"],trip,"replay seed")
                require(replay["verified"] and replay["divergence"] is None,"fresh replay divergence")
                match(replay["actionsReplayed"],len(steps),"replayed actions")
                exact += trace["end"]=="submitted" and not trace["episodeTimedOut"] and trace["rawReward"]==replay["rawReward"]==1
                decisions += len(trace["decisions"])
                sessions += len({d["session"] for d in trace["decisions"]})
                deadlines += trace["episodeTimedOut"]
                ends[trace["end"]] += 1
                checkpoints += replay["checkpointsVerified"]
                actions.update(step["action"] for step in steps)
                trip_counts = by_trip[trip]
                match(len(steps),trip_counts[{"whole":"solo","relay":"stitched"}[arm]],"usable labels per applicant")
                keep = min(trip_counts["solo"],trip_counts["stitched"])
                match(trip_counts["kept"],keep,"within-trip matching")
                ranked = sorted(range(len(steps)),key=lambda ix:digest(f"{trip}/{ix}".encode()))
                for ix in ranked[:keep]:
                    all_labels.append({"goal":trace["goal"],"observation":steps[ix]["observation"],
                                       "history":[s["action"] for s in steps[:ix]],"action":steps[ix]["action"]})
            match(all_labels,training[arm],"reconstructed labels and full stitched prefixes")
            cohort = report["collection"][c]
            stats = cohort[arm]
            check = {"attempts":48,"exactNativeReplays":exact,"executedActionCounts":dict(actions),
                     "decisions":decisions,"sessions":sessions,"nativeDeadlineExpiries":deadlines,"ends":dict(ends)}
            for k,v in check.items():
                match(stats[k],v,f"{c}/{arm}/{k}")
            match(stats["replay"]["checkpointsVerified"],checkpoints,"replayed handoffs")
            match(cohort["trainingExamplesSha256"][arm],digest(compact(all_labels)),"training-content hash")
            match(cohort["matchedLabelsPerArm"],len(all_labels),"balanced supervision count")
            match(cohort["retainedActionCounts"][arm],dict(Counter(s["action"] for s in all_labels)),"kept action types")
            for seed in SEEDS:
                policy = f"{c}-{arm}-{seed}"
                fit = report["fits"][policy]
                match(fit["examples"],len(all_labels),"fit labels")
                match(fit["examples_seen"],3*len(all_labels),"fit epochs")
                match(fit["updates"],3*math.ceil(len(all_labels)/4),"fit updates")
                match(fit["seed"],seed,"fit seed")
                match(fit["model_revision"],design["studentRevision"],"student revision")
                match(fit["weightsSha256"],digest((root/"adapters"/policy/"adapters.safetensors").read_bytes()),"fit bytes")
    for arm,prefix in (("whole","solo"),("relay","stitched")):
        for seed in SEEDS:
            for file in ("adapter_config.json","adapters.safetensors"):
                match(digest((root/"adapters"/f"archived-{arm}-{seed}"/file).read_bytes()),
                      design["inputs"][f"{prefix}-{seed}/{file}"],"archived control bytes")


def verify(dest, root=None):
    match(digest(LOCK.read_bytes()),LOCK_SHA,"prespecified lock SHA-256")
    design, report = read(LOCK), read(dest/"summary.json")
    match(report["design"],design,"design-to-report correspondence")
    rows, trips, panel = public_scores(dest,report,design)
    compare(rows,trips,panel,report)
    if root is not None:
        for f in ("scores","collection","fits","design"):
            match(digest((root/(f+".json")).read_bytes()),report["inputSha256"][f],f"{f} source file")
        raw_scoring(root,rows,design)
        raw_collection(root,design,report)
    return {"verified":True, "policies":len(rows), "episodes":sum(map(len,rows.values())),
            "publicScoreFileSha256":digest((dest/"scores.jsonl.gz").read_bytes()),
            "summarySha256":digest((dest/"summary.json").read_bytes()), "auditedLocalTraces":root is not None}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=RESULT)
    parser.add_argument("--run-directory",type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.release,args.run_directory),indent=2))
