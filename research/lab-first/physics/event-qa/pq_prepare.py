import json
import sys
import zipfile
from pathlib import Path

import requests

COMMIT = "03afdb0e6f9ed68d363a68eea5ca4fd90d53848e"
BASE = "https://codeload.github.com/atinpothiraj/pqsg/zip/" + COMMIT
NODES = {6: "A5", 7: "A7", 9: "A4", 20: "A5", 28: "P5", 32: "A5", 34: "A5", 21: "P5"}
METHODS = ["gpt5", "gpt54", "gpt55", "gemini", "gemini_pro"]


def answers(record):
    out = {}
    for qs in record["answers"].values():
        for k, obj in qs.items():
            response = str(obj["final_answer"]).lower()
            assert response in ("yes", "no"), response
            out[k] = [obj["question"], int(response == "yes")]
    return out


def main():
    path = Path("pq.zip")
    if not path.exists():
        r = requests.get(BASE, timeout=45)
        r.raise_for_status()
        path.write_bytes(r.content)
    sys.path.insert(0, f"{path.absolute()}/pqsg-{COMMIT}/pqsg")
    from score import tree_score

    with zipfile.ZipFile(path) as z:

        def read(n):
            data = json.loads(z.read(f"pqsg-{COMMIT}/data/{n}.json"))
            return {k["id"]: k for k in data}

        ratings = read("finephyeval")
        qa = read("human_qa_annotated_30")
        judges = {m: read("cached_qa_" + m) for m in METHODS}
    selected = {qa[i]["prompt"]: i for i in NODES}
    output = []
    for i, v in qa.items():
        if v["prompt"] not in selected:
            continue
        prompt_id = selected[v["prompt"]]
        key = NODES[prompt_id]
        human = answers(v)
        raw = {"human": v, **{k: r[i] for k, r in judges.items()}}
        d = {}
        for k, item in raw.items():
            assert (item["prompt"], item["model"]) == (v["prompt"], v["model"])
            a = answers(item)
            assert {x: b[0] for x, b in a.items()} == {
                x: b[0] for x, b in human.items()
            }
            d[k] = {
                "answers": {x: b[1] for x, b in a.items()},
                "overall": tree_score(item["answers"], item["psg"]["edges"]),
            }
        assert key in human
        assert ratings[i]["model"] == v["model"]
        output.append(
            {
                "id": i,
                "prompt_id": prompt_id,
                "model": v["model"],
                "key": key,
                "primary": prompt_id != 21,
                "prompt": v["prompt"],
                "url": ratings[i]["video_url"],
                "scores": ratings[i]["human"],
                "texts": {x: b[0] for x, b in human.items()},
                "answers": d,
            }
        )
    assert len(output) == 24
    Path("pq_items.json").write_text(json.dumps(output))


if __name__ == "__main__":
    main()
