"""Check the original WebShop evaluator on matched catalog products and original recorded purchases."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha1, sha256
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import zipfile

from audit import ARCHIVE, ROOT, fetch, terminal_checks

REVISION = "64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd"
MIRROR = "ce990fff5aee388db2706f07820c578ab68e0453"
CATALOG = {
    "items_shuffle_1000.json": ("items_shuffle_1000.json", "sha256", "30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269"),
    "items_ins_v2_1000.json": ("items_ins_v2_1000.json", "sha256", "f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f"),
    "items_shuffle_10000.json": ("subsets/10k/items_shuffle_10000.json", "sha256", "f17c8776cf9f34ad77a2e24b01fd9e722d2a3dbc210fd703c4a45bc43d806a0f"),
    "items_ins_v2_10000.json": ("subsets/10k/items_ins_v2_10000.json", "gitblob", "d35282dd19fd8d5c0a7b8046d1b355ba9b8e0cf8"),
}


def verified_files(checkout):
    actual = subprocess.check_output(["git","-C",checkout,"rev-parse","HEAD"],text=True).strip()
    assert actual==REVISION, "Original source revision differs"
    subprocess.run(["git","-C",checkout,"diff","--quiet","HEAD","--","web_agent_site","search_engine"],check=True)
    files = {}
    for name,(remote,algo,expected) in CATALOG.items():
        path = ROOT / ".local" / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/{MIRROR}/{remote}"
            tmp = path.with_suffix(".part")
            subprocess.run(["curl","--fail","--silent","--show-error","-L","--retry","3","-o",tmp,url],check=True)
        else:
            tmp = path
        data = tmp.read_bytes()
        value = sha256(data).hexdigest() if algo=="sha256" else sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        assert value==expected, f"Unexpected mirror bytes: {name}"
        if tmp!=path:
            tmp.replace(path)
        files[name] = path
    return files


def audit(checkout):
    fetch()
    files = verified_files(checkout)
    sys.path.insert(0,str(checkout))
    from web_agent_site.engine import engine, goal
    from importlib.metadata import version
    engine.DEFAULT_ATTR_PATH = str(files["items_ins_v2_10000.json"])
    engine.HUMAN_ATTR_PATH = str(checkout / "baseline_models/data/items_human_ins.json")
    random.seed(7401)
    with redirect_stdout(io.StringIO()):
        _,catalog,_,_ = engine.load_products(str(files["items_shuffle_10000.json"]))
    catalog_raw = {p["asin"]:p for p in json.loads(files["items_shuffle_10000.json"].read_text())}
    attr = json.loads(files["items_ins_v2_10000.json"].read_text())
    preview = json.loads(files["items_shuffle_1000.json"].read_text())
    preview_attr = json.loads(files["items_ins_v2_1000.json"].read_text())
    overlapping = [p for p in preview if p["asin"] in catalog_raw]
    tiers = Counter()
    counters = Counter()
    seen_products = set()
    errors = []
    components = Counter()
    mismatch_tiers = Counter()
    with zipfile.ZipFile(ARCHIVE) as z:
        for n in z.namelist():
            if not n.startswith("all_trajs/") or not n.endswith(".jsonl"):
                continue
            events = [json.loads(line) for line in z.open(n) if line.strip()]
            e = events[-1]
            if e["page"]!="done" or not terminal_checks(e)[0]:
                continue
            c = e["content"]
            if c["asin"] not in catalog:
                continue
            product = catalog[c["asin"]]
            seen_products.add(c["asin"])
            score, details = goal.get_reward(product,e["goal"],c["price"],c["options"],verbose=True)
            diff = abs(score - e["reward"])
            tiers["exact" if e["reward"]==1 else "zero" if e["reward"]==0 else "partial"] += 1
            counters["coveredPurchases"] += 1
            counters["matches"] += math.isclose(score,e["reward"],abs_tol=1e-8,rel_tol=0)
            counters["targetProduct"] += c["asin"]==e["goal"]["asin"]
            counters["alternativeProduct"] += c["asin"]!=e["goal"]["asin"]
            counters["selectedDimensions"] += len(c["options"])
            counters["unselectedMenuDimensions"] += len(set(product["options"])-set(c["options"]))
            counters["allSelectionsInNativeMenu"] += all(
                v in product["options"].get(k,[]) for k,v in c["options"].items())
            counters["ordersWithSelections"] += bool(c["options"])
            errors.append(diff)
            if diff > 1e-8:
                mismatch_tiers["exact" if e["reward"]==1 else "zero" if e["reward"]==0 else "partial"] += 1
                for field in ("r_type","r_att","r_option","r_price","query_match","category_match","title_score"):
                    if field in details and field in e["reward_info"] and not math.isclose(
                            details[field],e["reward_info"][field],abs_tol=1e-8,rel_tol=0):
                        components[field] += 1
    return {"originalSourceRevision":REVISION, "mirrorRevision":MIRROR,
            "catalogHashes":{k:{"method":v[1],"value":v[2]} for k,v in CATALOG.items()},
            "parsedProducts":len(catalog), "distinctPurchasedProductsCovered":len(seen_products),
            **dict(counters),"loggedScoreTiers":dict(tiers),"maximumAbsoluteError":max(errors,default=None),
            "disagreementAbsoluteErrors":sorted(round(x,9) for x in errors if x>1e-8),
            "disagreementLoggedScoreTiers":dict(mismatch_tiers),
            "disagreementLoggedVersusNativeComponents":dict(components),
            "previewProductsIn10k":len(overlapping),
            "previewRawRowsEqual":sum(p==catalog_raw[p["asin"]] for p in overlapping),
            "previewAttributeRowsEqual":sum(preview_attr.get(p["asin"])==attr.get(p["asin"]) for p in overlapping),
            "runtime":{"spacy":version("spacy"),"en_core_web_sm":goal.nlp.meta["version"],
                       "thefuzz":version("thefuzz"),"pyserini":version("pyserini")}}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkout",required=True,type=Path)
    args=p.parse_args()
    report=audit(args.checkout.resolve())
    (ROOT/"fidelity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
