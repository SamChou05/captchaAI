"""Choose one complete set of VBench-2.0 motion-order clips per prompt."""

import hashlib
import itertools
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HUMAN = "43fa5e07b892df16b90266cca352509d55db7873"
MEDIA = "f9ee15efcfb86d96bd5379e8d85f8d69b901aad1"
CODE = "fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"
DATA = "https://huggingface.co/datasets/Vchitect"
HBASE = f"{DATA}/VBench-2.0_human_annotation/resolve/{HUMAN}/"
VBASE = f"{DATA}/VBench-2.0_sampled_videos/resolve/{MEDIA}/"
META = f"https://raw.githubusercontent.com/Vchitect/VBench/{CODE}/VBench-2.0/prompts/meta_info/Motion_Order_Understanding.json"
INFO = f"https://huggingface.co/api/datasets/Vchitect/VBench-2.0_sampled_videos/revision/{MEDIA}?blobs=true"
FILES = {
    "order_vbench.json": HBASE + "Motion_Order_Understanding.json",
    "vid_vbench.json": INFO,
    "metadata.json": META,
    "arena.csv": HBASE + "VBench2_arena_feedback.csv",
}
MODELS = ["CogVideo", "HunyuanVideo", "Kling", "Sora"]
PAIRS = list(itertools.combinations(range(4), 2))


def read(path):
    return json.loads(Path(path).read_text())


def download(path, url, sha=None):
    import requests

    dst = Path(path)
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True, parents=True)
        for i in range(4):
            try:
                response = requests.get(url, timeout=50)
                response.raise_for_status()
                blob = response.content
                if sha:
                    assert hashlib.sha256(blob).hexdigest() == sha
                write = dst.with_suffix(".partial")
                write.write_bytes(blob)
                write.replace(dst)
                break
            except (requests.RequestException, AssertionError):
                if i == 3:
                    raise
                time.sleep(1)
    if sha:
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == sha


def index():
    src = read("order_vbench.json")
    bytext = {r["prompt_en"]: r for r in read("metadata.json")}
    file = {r["rfilename"]: r for r in read("vid_vbench.json")["siblings"]}
    groups = defaultdict(list)
    for r in src:
        groups[r["prompt_en"]].append(r)
    rng = np.random.default_rng(31584)
    panel = []
    all_scores = []
    for i, (prompt, sets) in enumerate(sorted(groups.items())):
        orders = bytext[prompt]["auxiliary_info"]
        which = int(rng.integers(len(sets)))
        for s, r in enumerate(sets):
            human = [r["human_anno"][MODELS[a]][MODELS[b]] for a, b in PAIRS]
            for k, (a, b) in enumerate(PAIRS):
                other = r["human_anno"][MODELS[b]][MODELS[a]]
                assert other == (1 - human[k] if human[k] != -1 else -1)
            all_scores.append(dict(case=i, seed=s, human=human))
        one = sets[which]
        clips = []
        for j, m in enumerate(MODELS):
            path = one["videos"][m]
            sha = file[path]["lfs"]["sha256"]
            clips.append(
                dict(
                    key=f"{i:03}_{j}",
                    media=path,
                    local=f"videos/{i:03}_{j}.mp4",
                    sha256=sha,
                )
            )
        hs = all_scores[-len(sets) + which]["human"]
        panel.append(
            dict(
                case=i, prompt=prompt, actions=orders, clips=clips, seed=which, human=hs
            )
        )
    return panel, all_scores


def get(obj):
    download(obj["local"], VBASE + obj["media"], obj["sha256"])


def arena():
    rows = [
        x.strip().split("\t")
        for x in Path("arena.csv").read_text().splitlines()
        if "Motion_Order_Understanding" in x
    ]
    return [r[:2] for r in rows]


if __name__ == "__main__":
    for name, url in FILES.items():
        download(name, url)
    panel, others = index()
    Path("arena_pairs.json").write_text(json.dumps(arena()) + "\n")
    Path("panel.json").write_text(json.dumps(panel, indent=2) + "\n")
    Path("all_labels.json").write_text(json.dumps(others) + "\n")
    if "--videos" in sys.argv:
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(get, [a for r in panel for a in r["clips"]]))
    print(len(panel))
