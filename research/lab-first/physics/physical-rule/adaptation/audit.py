"""Audit exact prompt, URL and generator exposure in public training metadata."""

import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

VF = "https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2/resolve/99b9935b00a205756c25b0555f2dcdc071281327/"
TR = "https://huggingface.co/datasets/INSAIT-Institute/TRAVL/resolve/18356f9d550ddb3412f54e29aeed933ade43c1f9/"
TR_API = "https://huggingface.co/api/datasets/INSAIT-Institute/TRAVL/revision/18356f9d550ddb3412f54e29aeed933ade43c1f9?blobs=true"


def download(path, url):
    p = Path(path)
    if not p.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", p], check=True)
    return json.loads(p.read_text())


def normal(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def metadata():
    v = download("vfr.json", VF + "data_27k_train_RL.json")
    vs = download("vfs.json", VF + "data_27k_train_SFT_no_CoT.json")
    items = {}
    for sample in v:
        items[sample["path"].rsplit("/", 1)[-1]] = sample["problem"]
    for sample in vs:
        items[sample["videos"][0].rsplit("/", 1)[-1]] = sample["conversations"][0]["value"]
    unique = set()
    for s in items.values():
        assert "and its text prompt:" in s
        unique.add(
            normal(s.split("and its text prompt:")[-1].split("Based on the video content")[0])
        )
    tr = download("trmeta.json", TR_API)
    files = {x["lfs"]["sha256"] for x in tr["siblings"] if x["rfilename"].endswith(".mp4")}
    trrows = download("trqa.json", TR + "TRAVL_QA.json")
    vid = {r["video"] for r in trrows}
    return items, unique, files, vid


def main():
    vf, caps, files, vid = metadata()
    m = list(map(json.loads, Path("blind_manifest.jsonl").read_text().splitlines()))
    saved = np.load("features.npz")
    sha = set(saved["sha256"])
    assert len(sha) == len(m) == 448
    prompts = {normal(v["caption"]) for v in m}
    with Path("train.data").open() as f:
        old = list(csv.DictReader(f))
    result = {
        "selected_clips": len(m),
        "unique_video_digests": len(sha),
        "prompts": len(prompts),
        "vp2": {
            "train": len(old),
            "train_generators": dict(
                Counter(x["video_url"].split("/")[3].split("_")[0] for x in old)
            ),
            "normalized_prompt_overlap": len(prompts & {normal(x["caption"]) for x in old}),
            "url_overlap": len({x["video_url"] for x in old} & {v["url"] for v in m}),
        },
        "vf2": {
            "training_paths": len(vf),
            "distinct_prompts": len(caps),
            "wan14B": sum(k.endswith("_w.mp4") for k in vf),
            "wan1.3B": sum(k.endswith("_v.mp4") for k in vf),
            "prompt_overlap": len(prompts & caps),
        },
        "travl": {
            "unique_files": len(files),
            "luma_named_videos": sum(x.startswith("luma_") for x in vid),
            "shared_sha256": len(sha & files),
        },
    }
    times = saved["seconds"]
    result["clip_durations"] = {g: sorted(set(times[j::2])) for j, g in enumerate(["wan", "ray2"])}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
