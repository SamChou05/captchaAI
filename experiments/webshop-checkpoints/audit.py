"""Aggregate the official WebShop human-session archive without exporting participant records."""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import subprocess
from urllib.parse import unquote, urlsplit
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / ".local/all_trajs.zip"
DIGEST = "346af5cf6b26cc218d5fe21058d0294c103022180510a3d999c34a37f84bc32f"
URL = "https://drive.usercontent.google.com/download?id=1GWC8UlUzfT9PRTRxgYOwuKSJp4hyV1dp&export=download&confirm=t"
PREFIXES = (1, 2, 4, 8, 10)


def verify_archive(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected official human archive")


def fetch():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = ARCHIVE.with_suffix(".part")
        subprocess.run(["curl","--fail","--silent","--show-error","-L","--retry","3","-o",tmp,URL],check=True)
        verify_archive(tmp)
        tmp.replace(ARCHIVE)
    verify_archive(ARCHIVE)


def goal_group(goal):
    text = " ".join(goal["instruction_text"].casefold().split())
    text = re.sub(r",?\s*and price lower than [\d,.]+ dollars[.!]?$", "", text)
    return sha256((goal["asin"] + "\0" + text).encode()).hexdigest()


def keywords(row):
    words = row["content"]["keywords"]
    return " ".join((words if isinstance(words,str) else " ".join(words)).casefold().split())


def ranked(row):
    return row["content"]["search_result_asins"]


def terminal_checks(rec):
    if rec is None:
        return False, False, ["missingFinalPurchase"]
    issues = []
    content = rec["content"]
    goal = rec["goal"]
    info = rec["reward_info"]
    parts = [unquote(p) for p in urlsplit(rec["url"]).path.split("/",4)]
    valid_route = len(parts)==5 and parts[1]=="done" and parts[3]==content["asin"]
    try:
        valid_options = valid_route and ast.literal_eval(parts[4]) == content["options"]
    except (ValueError,SyntaxError):
        valid_options=False
    if not valid_route: issues.append("purchaseRouteMismatch")
    if not valid_options: issues.append("purchaseOptionMismatch")
    reward, price = rec["reward"], content["price"]
    valid_score = isinstance(reward,(int,float)) and math.isfinite(reward) and 0<=reward<=1
    valid_price = isinstance(price,(int,float)) and math.isfinite(price) and price>=0
    if not valid_score: issues.append("scoreRange")
    if not valid_price: issues.append("priceRange")
    structure = not issues
    a,o = len(goal["attributes"]),len(goal["goal_options"])
    if (goal["price_upper"]<=0 or info.get("r_price") != (price<=goal["price_upper"])):
        issues.append("priceFactorMismatch")
    try:
        calc = info["r_type"]*(a*info["r_att"] + (o*info["r_option"] if o else 0) + info["r_price"])/(a+o+1)
        if not math.isclose(calc,reward,abs_tol=1e-8):
            issues.append("recordedFactorRecompositionMismatch")
    except (KeyError,TypeError):
        issues.append("missingRecordedFactor")
    return structure, structure and not issues, issues


def audit_episode(events):
    if not events:
        raise ValueError("Empty episode without qualifying goal")
    first=next((i for i,e in enumerate(events) if e.get("page")=="search_results"),None)
    terminal=events[-1] if events[-1].get("page")=="done" else None
    structure, verified, issues=terminal_checks(terminal)
    start_goal=events[0]["goal"]
    changed_goal=any(e["goal"]!=start_goal for e in events)
    if changed_goal:
        issues.append("changedGoal")
    n_done=sum(e["page"]=="done" for e in events)
    if n_done>1: issues.append("multipleDoneEvents")
    if n_done and not terminal: issues.append("purchaseBeforeFinalEvent")
    comparable = bool(structure and first is not None and not changed_goal)
    tier=("unverified" if not verified or changed_goal else
          "exact" if terminal["reward"]==1 else "zero" if terminal["reward"]==0 else "partial")
    initial=ranked(events[first]) if first is not None else []
    later=events[first+1:] if first is not None else []
    bought=terminal["content"]["asin"] if comparable else None
    rank=initial.index(bought)+1 if bought is not None and bought in initial else 0
    if not comparable:
        exposure="unverifiedPurchaseOrCheckpoint"
    elif rank:
        exposure="initialPage"
    else:
        reached=next((r for r in later if r["page"]=="search_results" and bought in ranked(r)),None)
        if reached is None: exposure="neverInRankedList"
        elif keywords(reached)!=keywords(events[first]): exposure="differentQuery"
        elif reached["content"]["page"]!=events[first]["content"]["page"]: exposure="sameQueryDifferentPage"
        else: exposure="sameQuerySamePageAgain"
    viewed={r["content"]["asin"] for r in later if r["page"] in ("item_page","item_sub_page")}
    opts=[r for r in later if r["page"]=="item_page" and r["content"].get("options")]
    edits=sum(a["page"]==b["page"]=="item_page" and a["content"]["asin"]==b["content"]["asin"]
              and a["content"]["options"]!=b["content"]["options"] for a,b in zip(later,later[1:]))
    terminal_opts=len(terminal["content"].get("options",{})) if structure else 0
    return {"group":goal_group(start_goal),"issues":issues,"terminal":bool(terminal),
            "structure":structure,"verifiedScore":verified,"checkpoint":first is not None,
            "comparable":comparable,"tier":tier,"rank":rank,"exposure":exposure,
            "slate":len(initial),"distinctSlate":len(set(initial)),"viewed":len(viewed),
            "inspectedOnSlate":len(viewed.intersection(initial)),"inspectedOffSlate":len(viewed.difference(initial)),
            "optionGoal":bool(start_goal["goal_options"]),"terminalOptions":terminal_opts,
            "optionedItemViews":len(opts),"adjacentOptionChanges":edits,
            "detailTabs":sum(r["page"]=="item_sub_page" for r in later)}


def distribution(values):
    ordered=sorted(values)
    return {"total":sum(values),"mean":mean(values),"median":median(values),
            "p90":ordered[math.ceil(0.9*len(ordered))-1],"max":max(values)}


def clustered(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    packed=[]
    for key in sorted(groups):
        cluster=groups[key]
        packed.append((len(cluster),sum(0<r["rank"]<=10 for r in cluster),
                       sum(0<r["rank"]<=10 and r["tier"]=="exact" for r in cluster)))
    gen=random.Random(7401)
    draws=[[],[]]
    for _ in range(10000):
        sample=gen.choices(packed,k=len(packed))
        n,a,b=map(sum,zip(*sample))
        draws[0].append(a/n)
        draws[1].append(b/n)
    out={}
    for k,name in enumerate(("eventualChoiceReach","verifiedExactAndChoiceReach"),1):
        series=sorted(draws[k-1])
        out[name]={"episodeWeighted":sum(p[k] for p in packed)/len(rows),
                   "oneVotePerGoal":mean(p[k]/p[0] for p in packed),
                   "goalClusterBootstrap95":[series[249],series[9749]]}
    return {"groups":len(groups),"maxEpisodesPerGoal":max(x[0] for x in packed),"rates":out}


def summarize(rows):
    available=[r for r in rows if r["checkpoint"]]
    tiers={}
    for tier in ("all","exact","partial","zero","unverified"):
        part=[r for r in rows if tier=="all" or r["tier"]==tier]
        tiers[tier]={"episodes":len(part),"verifiedChoiceAtCheckpoint":sum(r["comparable"] for r in part),
                     "firstPagePrefix":{str(k):sum(0<r["rank"]<=k for r in part) for k in PREFIXES},
                     "exposure":dict(Counter(r["exposure"] for r in part))}
    return {"archiveSha256":DIGEST,"episodes":len(rows),"withFinalDone":sum(r["terminal"] for r in rows),
            "validTerminalPurchase":sum(r["structure"] for r in rows),"recomposedScore":sum(r["verifiedScore"] for r in rows),
            "issues":dict(Counter(i for r in rows for i in r["issues"])),"withFirstCheckpoint":len(available),
            "initialSlate":distribution([r["slate"] for r in available]),
            "initialSlateLengths":dict(sorted(Counter(r["slate"] for r in available).items())),
            "episodesWithDuplicateInitialAsin":sum(r["slate"]!=r["distinctSlate"] for r in available),
            "reachByReward":tiers,"clustered":clustered(rows),
            "inspections":{"distinctProducts":distribution([r["viewed"] for r in available]),
                "firstSlate":distribution([r["inspectedOnSlate"] for r in available]),
                "outsideFirstSlate":distribution([r["inspectedOffSlate"] for r in available]),
                "multipleProducts":sum(r["viewed"]>=2 for r in available),
                "atLeastTwoFirstSlate":sum(r["inspectedOnSlate"]>=2 for r in available),
                "episodesWithDetailsTab":sum(r["detailTabs"]>0 for r in available),
                "detailTabViews":sum(r["detailTabs"] for r in available),
                "firstPageInspectionFraction":mean(r["inspectedOnSlate"]/r["distinctSlate"]
                      for r in available if r["distinctSlate"])},
            "options":{"goalsRequestingOptions":sum(r["optionGoal"] for r in rows),
                "configuredTerminalPurchases":sum(r["terminalOptions"]>0 for r in rows),
                "selectedDimensionCount":dict(sorted(Counter(r["terminalOptions"] for r in rows if r["structure"]).items())),
                "episodesWithOptionedItemView":sum(r["optionedItemViews"]>0 for r in available),
                "episodesWithAdjacentOptionChange":sum(r["adjacentOptionChanges"]>0 for r in available),
                "adjacentOptionChanges":sum(r["adjacentOptionChanges"] for r in available)}}


def run():
    fetch()
    with zipfile.ZipFile(ARCHIVE) as z:
        members=sorted(n for n in z.namelist() if re.fullmatch(r"all_trajs/[^/]+\.jsonl",n))
        assert len(members)==len(set(members))
        rows=[audit_episode([json.loads(line) for line in z.open(n) if line.strip()]) for n in members]
    report=summarize(rows)
    (ROOT/"results.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
