"""Choose paired ordinary scenarios with at least two ratings for each video."""

import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REV = "daafe35165db3c3f6832d92039c9ae8d6808274a"
SOURCE = "NU-World-Model-Embodied-AI/phyground"
BASE = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}"
MODELS = {"veo": "veo-3.1", "wan": "wan2.2-i2v-a14b"}
METRICS = ["PTV", "persistence", "SA"]
SKIP = r"\b(knife|blade|fire|burn\w*|candle\w*|matchstick\w*|matches|lit match|flame\w*|lighter|sparks?|ignite\w*|scissors|sharp\w*|arrow|shoot\w*|gun|explode\w*|break\w*|broken|shatter\w*|crush\w*|burst\w*|\w*hammer\w*|weapon|slingshot|bullet|cannon\w*|explos\w*|smoke|needle\w*|sever\w*|cut\w*|punch\w*|drill\w*|axe|axes|archer|sword\w*|accident\w*|drown\w*|crash\w*|slap\w*|smash\w*|dart\w*|kick\w*|fork|torch|pistol|pound\w*|shotgun|javelin|shot put|somersault|bobsled|punctur\w*|luger|discus|projectile|slingshot|tackle\w*|checks another|skaters collide|players collide|collides|high speed|great force)\b"


def read(src):
    prompts = json.loads((src / "prompts/phyground.json").read_text())
    votes = defaultdict(dict)
    for path in sorted((src / "annotations").glob("*.json")):
        u = json.loads(path.read_text())
        for obj in u["annotations"]:
            if len(obj["scores"]["general"]) != 3:
                continue
            key = (obj["prompt_id"], obj["model"])
            pid = int(u["annotator_id"].split("_")[-1])
            assert pid not in votes[key]
            votes[key][pid] = [obj["scores"]["general"][m] for m in METRICS]
    rows = []
    for p in prompts:
        if re.search(SKIP, p["prompt"], re.I):
            continue
        i = p["id"]
        if not all(len(votes[i, k]) >= 2 for k in MODELS.values()):
            continue
        base = p["id_stem"]
        related = base
        if "perspective-" in base:
            related = base.split("trimmed-")[-1]
        for name, model in MODELS.items():
            clip = f"videos/{model}/{base}.mp4"
            rows.append(
                dict(
                    id=f"{i}_{name}",
                    gen=name,
                    prompt=p["prompt"],
                    group=related,
                    prompt_id=i,
                    local=clip,
                    votes=votes[i, model],
                )
            )
    return rows


def obtain(row):
    p = Path(row["local"])
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        old = src / p
        if old.is_file():
            p.symlink_to(old.resolve())
        else:
            for i in range(5):
                try:
                    res = requests.get(BASE + "/" + str(p), timeout=65)
                    res.raise_for_status()
                    assert b"ftyp" in res.content[:36]
                    p.write_bytes(res.content)
                    break
                except requests.RequestException:
                    if i == 4:
                        raise
                    time.sleep(1 + i)
    row["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return row


if __name__ == "__main__":
    src = Path(sys.argv[1])
    data = read(src)
    print("clips", len(data), flush=True)
    Path("inputs.json").write_text(json.dumps({r["id"]: r["local"] for r in data}))
    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(obtain, data))
    Path("manifest.json").write_text(json.dumps(rows))
