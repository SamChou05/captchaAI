"""Validate native search, visible options, and local purchase in the original Flask app."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys

from bs4 import BeautifulSoup
from audit import ROOT
from fidelity import verified_files


def smoke(checkout):
    files=verified_files(checkout)
    for name in ("items_shuffle_1000.json","items_ins_v2_1000.json"):
        assert (checkout/"data"/name).read_bytes()==files[name].read_bytes()
    assert (checkout/"data/items_human_ins.json").read_bytes()==(checkout/"baseline_models/data/items_human_ins.json").read_bytes()
    sys.path.insert(0,str(checkout))
    from web_agent_site import app as env

    def html(response):
        if response.status_code!=200:
            raise ValueError(f"Native request returned {response.status_code}")
        return BeautifulSoup(response.data,"html.parser")

    def buy(client, target, options):
        item=html(client.get(target["href"]))
        for value in options:
            radio=next((r for r in item.select("input[type=radio]") if r.get("value")==value),None)
            if radio is None:
                return None
            item=html(client.get(radio["data-url"]))
        form=next(f for f in item.select("form") if "/done/" in f.get("action",""))
        return float(html(client.post(form["action"])).select_one("#reward pre").get_text(strip=True))

    random.seed(42)
    with redirect_stdout(io.StringIO()), env.app.test_client() as client:
        html(client.get("/fixed_0"))
        for i,g in enumerate(env.goals):
            if not g["goal_options"]:
                continue
            session="/fixed_"+str(i)
            html(client.get(session))
            results=html(client.post(session,data={"search_query":g["name"]},follow_redirects=True))
            links=results.select("a.product-link")
            target=next((a for a in links if a.get_text(strip=True)==g["asin"]),None)
            other=next((a for a in links if a!=target),None)
            if target is None or other is None:
                continue
            right=buy(client,target,g["goal_options"])
            omitted=buy(client,target,[])
            different=buy(client,other,[])
            if right==1 and omitted<right and different<right:
                return {"indexedProducts":len(env.product_item_dict),"eligibleHumanGoals":len(env.goals),
                        "visibleCandidates":len(links),"selectedOptionDimensions":len(g["goal_options"]),
                        "nativeCorrect":right,"nativeOmittedOptions":omitted,"nativeOtherCandidate":different}
    raise ValueError("Failed to exercise a discriminating native purchase")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkout",required=True,type=Path)
    result=smoke(parser.parse_args().checkout.resolve())
    (ROOT/"smoke.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
