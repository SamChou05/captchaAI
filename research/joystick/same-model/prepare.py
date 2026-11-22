"""Prepare 64 same-checkpoint VBench pairs from 64 previously uninspected images."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "Vchitect/VBench-I2V_sampled_video"
REVISION = "d1977eff951fad22ac7ac11059f6939f570a78eb"
META_COMMIT = "fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"
SOURCE = f"https://raw.githubusercontent.com/Vchitect/VBench/{META_COMMIT}/vbench2_beta_i2v/vbench2_i2v_full_info.json"
SOURCE_SHA = "8cf4d34dc11779a336c216a1a71d482927cfa24a1bf736ab5c92425609f129f8"
MODEL = "Wan2.2-I2V-A14B (w:o prompt-optimized)"
FILES = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{quote(MODEL)}"
VIDEOS = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
SEED = 57031
BANK_SHA = "9c458e30339cb006a10e50a5a2c5aecf8e78312c8b60da2ec02bdf2467fbfbb8"
COMMANDS = {"pans left": "L", "pans right": "R", "tilts up": "U", "tilts down": "D"}
# SHA-256 prefixes of the source image names in the earlier 16-pair feasibility bank.
EXCLUDE = {
    "a01a5e9685a4",
    "37e04bb5d686",
    "02aeb22542ae",
    "010b79ff6fd9",
    "8f161ea11d28",
    "6fbc162389a6",
    "44809393258e",
    "b16f62722f52",
    "b727d3217e06",
    "ae87f4ebe7c8",
    "2c67d8a58195",
    "e600fddc0958",
    "ebfed2cff85f",
    "ce056c4bc732",
    "299445fc2579",
    "e7f0fb7a75a9",
}


def get(url):
    with requests.Session() as session:
        retry = Retry(
            total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        r = session.get(url, timeout=60)
        r.raise_for_status()
        return r


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(url, dest, sha):
    if dest.exists() and digest(dest.read_bytes()) == sha:
        return
    data = get(url).content
    if digest(data) != sha:
        raise ValueError(f"Hash mismatch for {dest}")
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(dest)


def metadata(out):
    prompts = out / "source.json"
    verified(SOURCE, prompts, SOURCE_SHA)
    index = out / f"files-{REVISION}.json"
    if not index.exists():
        rows = []
        url = FILES
        while url:
            r = get(url)
            rows.extend(r.json())
            url = r.links.get("next", {}).get("url")
        index.write_text(json.dumps(rows))
    files = {r["path"]: r for r in json.loads(index.read_text())}
    assert len(files) == 5590
    pool = defaultdict(dict)
    for p in json.loads(prompts.read_text()):
        if "camera_motion" not in p["dimension"]:
            continue
        prompt = p["prompt_en"]
        motion = prompt.split(", camera ")[-1]
        if motion not in COMMANDS:
            continue
        assert motion not in pool[p["image_name"]]
        outputs = [files[f"{MODEL}/{prompt}-{idx}.mp4"] for idx in range(5)]
        pool[p["image_name"]][motion] = p, outputs
    assert len(pool) == 109 and all(len(opts) == 4 for opts in pool.values())
    return pool


def sample(pool):
    names = sorted(n for n in pool if digest(n.encode())[:12] not in EXCLUDE)
    assert len(names) == 93
    rng = random.Random(SEED)
    selected = rng.sample(names, 64)
    assignments = list(COMMANDS) * 16
    rng.shuffle(assignments)
    result = []
    for i, (scene, motion) in enumerate(zip(selected, assignments), 1):
        meta, candidates = pool[scene][motion]
        pair = {
            "pair_id": f"wan_{i:02}",
            "image": scene,
            "category": meta["image_type"],
            "command": COMMANDS[motion],
            "instruction": motion,
            "prompt": meta["prompt_en"],
            "model": MODEL,
        }
        for side, idx in zip(("A", "B"), rng.sample(range(5), 2)):
            r = candidates[idx]
            pair[side] = {
                "sample_index": idx,
                "url": VIDEOS + quote(r["path"]),
                "sha256": r["lfs"]["oid"],
                "bytes": r["size"],
                "video": f"media64/wan_{i:02}_{side}.mp4",
            }
        result.append(pair)
    return result


def main(out):
    (out / "media64").mkdir(exist_ok=True, parents=True)
    pairs = sample(metadata(out))
    videos = [p[side] for p in pairs for side in ("A", "B")]
    assert len({v["sha256"] for v in videos}) == 128
    desc = json.dumps(pairs, indent=2) + "\n"
    if digest(desc.encode()) != BANK_SHA:
        raise ValueError("The sample does not match the frozen bank manifest")
    print(
        "manifest",
        digest(desc.encode()),
        sum(v["bytes"] for v in videos),
        "bytes",
        flush=True,
    )

    def fetch(v):
        verified(v["url"], out / v["video"], v["sha256"])

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch, videos))
    (out / "bank64.json").write_text(desc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
