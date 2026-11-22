"""Save anonymous general ratings across all benign conditions and detailed ratings on the Veo panel."""

import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from sample import METRICS, MODELS, SKIP


def extract(folder):
    prompts = {
        r["id"]: r
        for r in json.loads((folder / "prompts/phyground.json").read_text())
        if not re.search(SKIP, r["prompt"], re.I)
    }
    panel = json.loads(Path("manifest.json").read_text())[::2]
    ids = {r["prompt_id"]: r["id"] for r in panel}
    all_scores = defaultdict(dict)
    laws = defaultdict(dict)
    for p in sorted((folder / "annotations").glob("*.json")):
        row = json.load(p.open())
        pid = int(row["annotator_id"].rsplit("_", 1)[1])
        for r in row["annotations"]:
            if r["prompt_id"] not in prompts:
                continue
            name = r["model"]
            ratings = r["scores"]["general"]
            if all(k in ratings for k in METRICS):
                k = (r["prompt_id"], name)
                all_scores[k][pid] = [ratings[m] for m in METRICS]
            if name == MODELS["veo"] and r["prompt_id"] in ids:
                score = {
                    m: v
                    for m, v in r["scores"]["physical"].items()
                    if m not in r["na_laws"]
                }
                laws[ids[r["prompt_id"]]][pid] = score
    all_scores = [
        dict(prompt_id=i, model=name, votes=v)
        for (i, name), v in sorted(all_scores.items())
    ]
    for name, val in [("broad", all_scores), ("laws", laws)]:
        data = json.dumps(val, sort_keys=True).encode()
        Path(name + ".json.gz").write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
