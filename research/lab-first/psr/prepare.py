"""Pin safe task families by sorted post index in the immutable public release."""

import csv
import hashlib
import io
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

URL = "https://huggingface.co/spaces/PSRDataset/PSR-Battle-Results/resolve/a9b5784fad9f0e2b6a7d9169ececad8f4077bd0a/combined_human_ratings.csv"
SHA = "edf289dc4f2cfe1aea7cecc5d18fb4ff32f77298e757aee646092a0bf372704f"
BASE = "https://huggingface.co/datasets/PSRDataset/PSR_BattlePairs_Images/resolve/8a00286a6e1c05123d0363c2c12a3697994b674b/"
REPO = "https://huggingface.co/api/datasets/PSRDataset/PSR_BattlePairs_Images/revision/8a00286a6e1c05123d0363c2c12a3697994b674b?blobs=true"
# Explicit object/landscape/animal/graphic-only requests. Selection uses text and number of votes only.
REQUESTS = {
    16: "animal",
    19: "graphic",
    20: "object",
    25: "scene",
    57: "scene",
    94: "scene",
    112: "animal",
    121: "scene",
    142: "scene",
    153: "object",
    159: "animal",
    167: "graphic",
    179: "graphic",
    180: "animal",
    184: "graphic",
    188: "animal",
    194: "graphic",
    200: "scene",
    210: "animal",
    212: "animal",
    215: "animal",
    219: "scene",
    221: "animal",
    222: "graphic",
    223: "graphic",
    227: "animal",
    228: "graphic",
    230: "graphic",
    235: "animal",
    237: "scene",
    251: "scene",
    252: "scene",
    256: "scene",
    263: "animal",
    271: "scene",
    282: "animal",
    290: "graphic",
    297: "object",
    301: "graphic",
    304: "animal",
    307: "animal",
    308: "scene",
    309: "graphic",
    310: "scene",
    317: "animal",
    320: "animal",
    343: "animal",
    362: "graphic",
    377: "object",
    384: "object",
    385: "object",
    388: "scene",
}


def download(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "50", url]
    )


def getrows():
    data = download(URL)
    assert hashlib.sha256(data).hexdigest() == SHA
    return list(csv.DictReader(io.StringIO(data.decode())))


def gethashes():
    file = Path("hashes.json")
    if not file.exists():
        data = json.loads(download(REPO))
        file.write_text(
            json.dumps(
                {
                    r["rfilename"]: r.get("lfs", {}).get("sha256", r.get("blobId"))
                    for r in data["siblings"]
                }
            )
        )
    return json.loads(file.read_text())


def prepare():
    rs = getrows()
    hashes = gethashes()
    post = {k: i for i, k in enumerate(sorted({r["post_id"] for r in rs}))}
    g = defaultdict(list)
    for r in rs:
        g[r["unique_id"]].append(r)
    panel = []
    for uid, group in sorted(g.items()):
        r = group[0]
        idx = post[r["post_id"]]
        if idx not in REQUESTS or len(group) < 2:
            continue
        paths = [
            r[k + "_url"].split("/main/")[1]
            for k in ["source_image", "human_edit", "ai_edit"]
        ]
        for k in [
            "source_image_url",
            "human_edit_url",
            "ai_edit_url",
            "ai_model_name",
            "instruction",
            "post_id",
        ]:
            assert len({s[k] for s in group}) == 1
        if len({s["start_time"] for s in group}) != len(group):
            continue
        row = {
            "request": idx,
            "type": REQUESTS[idx],
            "uid": uid,
            "generator": r["ai_model_name"].strip(),
            "creativity": r["creativity_index"],
            "paths": paths,
            "hashes": [hashes[p] for p in paths],
            "votes": [s["winner"] for s in group],
            "durations": [float(s["duration_seconds"]) for s in group],
        }
        panel.append(row)
    rng = random.Random(250516181)
    rng.shuffle(panel)
    for ix, r in enumerate(panel):
        r.update(id=f"{ix + 1:03d}", human_a=rng.random() < 0.5)
    # An original-only preview eliminated eight ambiguous or person-focused requests.
    accepted = json.loads(Path("prompts.json").read_text())
    panel = [r for r in panel if str(r["request"]) in accepted]
    assert len(panel) == 86 and len(accepted) == 44
    source_requests = defaultdict(set)
    for r in panel:
        for digest in r["hashes"]:
            source_requests[digest].add(r["request"])
    assert all(len(group) == 1 for group in source_requests.values())
    Path("private.json").write_text(json.dumps(panel))
    print(
        "pairs",
        len(panel),
        "posts",
        len({r["request"] for r in panel}),
        "hashes",
        len({h for r in panel for h in r["hashes"]}),
    )


if __name__ == "__main__":
    prepare()
