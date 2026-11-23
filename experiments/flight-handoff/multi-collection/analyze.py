"""Paired, fixed-fit and corpus-resampled estimates for the flight collection study."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paired_inference import paired_comparison


CORPORA = ("a", "b", "c")
SEEDS = (7, 17, 27)
ARMS = ("whole", "relay")
DRAWS = 10000
TRIP_BOOTSTRAP_SEED = 34729
CORPUS_BOOTSTRAP_SEED = 62147
MARGIN = .10
ENDS = {"submitted", "environment-ended-during-decision", "environment-ended-during-action",
        "invalid-action", "ui-action-timeout", "repeated-no-op", "action-budget"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def policy(corpus, arm, seed):
    return f"{corpus}-{arm}-{seed}"


def read_inputs(directory):
    data, digests = {}, {}
    for name in ("design", "collection", "fits", "scores"):
        raw = (directory / (name + ".json")).read_bytes()
        data[name], digests[name] = json.loads(raw), sha256(raw).hexdigest()
    goals = data["design"]["evaluation"]
    ids = [row[0] for row in goals]
    require(len(ids) == len(set(ids)) == 1325 and all(type(i) is int for i in ids), "Invalid locked trip IDs")
    hashes = [row[1] for row in goals]
    require(len(set(hashes)) == len(ids) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes),
            "Each test case must have a unique locked goal hash")
    for name in ("collection","fits"):
        require(isinstance(data[name], (list,dict)) and len(data[name]) > 0, f"Missing {name} report")
    complete, subset = set(ids), set(ids[:375])
    contracts = {"base": complete}
    for c in ("archived", *CORPORA):
        for arm in ARMS:
            for seed in SEEDS:
                contracts[policy(c,arm,seed)] = complete if c == "archived" else subset
    rows = {k:{} for k in contracts}
    for row in data.pop("scores"):
        p, t, end, reward = (row[k] for k in ("policy","trip","end","rawReward"))
        require(p in contracts and type(t) is int and t in contracts[p] and t not in rows[p],
                f"Duplicate or unexpected case {p} {t}")
        require(end in ENDS, "Unknown episode end")
        require(reward is None or (type(reward) in (float,int) and math.isfinite(reward) and -1 <= reward <= 1),
                "Invalid native reward")
        timeout, exact = row["episodeTimedOut"], row["exact"]
        require(type(timeout) is bool and type(exact) is bool, "Missing explicit timeout or exact flag")
        require((end != "submitted" and not timeout) or reward is not None, "Missing terminal reward")
        require(exact == (end == "submitted" and not timeout and reward == 1), "Exact versus native reward mismatch")
        require(type(row["decisions"]) is int and 1 <= row["decisions"] <= 12, "Invalid decision count")
        rows[p][t] = row
    for p, expected in contracts.items():
        require(set(rows[p]) == expected, f"Missing cases for {p}")
    return data, digests, ids, rows


def summary(rows):
    rows = list(rows)
    n = len(rows)
    exact = sum(r["exact"] for r in rows)
    return {"cases": n, "exact": exact, "exactRate": exact/n, "episodeTimeouts": sum(r["episodeTimedOut"] for r in rows),
            "ends": dict(sorted(Counter(r["end"] for r in rows).items())), "totalDecisions": sum(r["decisions"] for r in rows),
            "meanRewardWithUnfinishedMinusOne":sum(-1 if r["rawReward"] is None else r["rawReward"] for r in rows)/n}


def pair_counts(whole, relay):
    n = len(whole)
    require(n and len(relay) == n, "Unpaired outcomes")
    both = sum(w and r for w,r in zip(whole,relay))
    left, right = sum(whole), sum(relay)
    return {"cases":n, "wholeExact":left, "relayExact":right, "both":both, "wholeOnly":left-both,
            "relayOnly":right-both, "neither":n-left-right+both, "relayMinusWhole":(right-left)/n}


def percentile(draws):
    draws.sort()
    # Nearest-rank 2.5% and 97.5% empirical quantiles.
    return [draws[math.ceil(.025*len(draws))-1], draws[math.ceil(.975*len(draws))-1]]


def bootstraps(delta, draw_count=DRAWS):
    # delta[corpus][seed][trip] is a paired difference in {-1,0,+1}.
    n = len(delta[0][0])
    m = len(delta)
    k = len(delta[0])
    require(n and k and all(len(c)==k and all(len(v)==n for v in c) for c in delta), "Unbalanced bootstrap cube")
    sums = [sum(v[t] for c in delta for v in c) for t in range(n)]
    rng = random.Random(TRIP_BOOTSTRAP_SEED)
    fixed = [sum(rng.choices(sums,k=n))/(n*m*k) for _ in range(draw_count)]
    rng = random.Random(CORPUS_BOOTSTRAP_SEED)
    cross = []
    for _ in range(draw_count):
        # Reuse a single sampled set of case indices across all models. Bootstrap
        # seed pairs inside each selected corpus, including duplicate draws.
        trips = rng.choices(range(n),k=n)
        chosen = Counter((c,s) for c in rng.choices(range(m),k=m) for s in rng.choices(range(k),k=k))
        total = sum(weight * sum(map(delta[c][s].__getitem__,trips)) for (c,s),weight in chosen.items())
        cross.append(total/(n*m*k))
    return {"relayMinusWhole":sum(sums)/(n*m*k),"cases":n,"collectionCorpora":m,"matchedFitsPerCorpus":k,
            "draws":draw_count,"conditionalPairedTripPercentile95":percentile(fixed),
            "descriptiveCorpusFitTripPercentile95":percentile(cross)}


def archived_bounds(whole,relay):
    # Reproduce the historical simultaneous one-sided rule exactly. A separate
    # two-sided familywise interval allocates alpha over both directions.
    one_sided = paired_comparison(whole,relay,len(SEEDS))
    lower = paired_comparison(whole,relay,2*len(SEEDS))["simultaneousLower95"]
    upper = -paired_comparison(relay,whole,2*len(SEEDS))["simultaneousLower95"]
    if lower > -MARGIN:
        direction = "loss-within-margin"
    elif upper < -MARGIN:
        direction = "loss-exceeds-margin"
    else:
        direction = "unresolved"
    return {**pair_counts(whole,relay), "simultaneousOneSidedLower95":one_sided["simultaneousLower95"],
            "passesPrespecifiedOneSidedNI":one_sided["clearsTenPointMargin"],
            "simultaneousTwoSided95":[lower,upper],"twoSidedMarginClassification":direction}


def analyze(directory,dest):
    data, digests, ids, rows = read_inputs(directory)
    main = ids[:375]
    vec = lambda p, trips: [rows[p][t]["exact"] for t in trips]
    by_corpus, delta = {}, []
    for c in CORPORA:
        per_seed, corpus = {}, []
        for s in SEEDS:
            w, r = [vec(policy(c,arm,s),main) for arm in ARMS]
            per_seed[str(s)] = pair_counts(w,r)
            corpus.append([int(b)-int(a) for a,b in zip(w,r)])
        denom = len(main)*len(SEEDS)
        whole_exact = sum(p["wholeExact"] for p in per_seed.values())
        relay_exact = sum(p["relayExact"] for p in per_seed.values())
        by_corpus[c] = {"wholeRate":whole_exact/denom,"relayRate":relay_exact/denom,
                        "relayMinusWhole":(relay_exact-whole_exact)/denom,"matchedSeeds":per_seed}
        delta.append(corpus)
    primary = bootstraps(delta)
    for arm in ARMS:
        primary[f"{arm}Rate"] = sum(v[f"{arm}Rate"] for v in by_corpus.values())/len(by_corpus)
    archived = {}
    for s in SEEDS:
        w,r = [vec(policy("archived",arm,s),ids) for arm in ARMS]
        archived[str(s)] = archived_bounds(w,r)
    report = {**data,"inputSha256":digests,"uniqueTrips":len(ids),"evaluationEpisodes":sum(map(len,rows.values())),
              "primary":primary,"perNewCorpus":by_corpus,
              "perPolicy":{p:summary(cases.values()) for p,cases in sorted(rows.items())},
              "archivedOnSame375":{p:summary(cases[t] for t in main) for p,cases in sorted(rows.items())
                                   if p=="base" or p.startswith("archived-")},
              "archived1325Pairs":archived,
              "archivedAllThreePassOneSidedNI":all(r["passesPrespecifiedOneSidedNI"] for r in archived.values()),
              "intervals":{"margin":MARGIN,"familyAlpha":.05,"newConditionalSeed":TRIP_BOOTSTRAP_SEED,
                           "newCrossedSeed":CORPUS_BOOTSTRAP_SEED,"archivedOneSidedComponentTail":.05/(2*len(SEEDS)),
                           "archivedTwoSidedComponentTail":.05/(4*len(SEEDS))}}
    dest.mkdir(parents=True,exist_ok=True)
    compact = [json.dumps(row,separators=(",",":")) for _, cases in sorted(rows.items()) for _,row in sorted(cases.items())]
    (dest/"scores.jsonl.gz").write_bytes(gzip.compress(("\n".join(compact)+"\n").encode(),mtime=0))
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory,args.destination)["primary"],indent=2))
