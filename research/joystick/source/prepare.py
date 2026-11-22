"""Prepare the pinned WorldReward-Bench pairs in an external directory."""

import argparse
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests

REPO = "CodeGoat24/WorldReward-Bench"
REVISION = "4a4dae3c940f234944bd2151f17cfbb1bfab8049"
BENCH_SHA = "d0ab7165fd79c22a9bb2638a9cdc49ee10a445c04ad611bd773e21cb23d3fb27"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
FAMILIES = Path(__file__).with_name("scene_families.json")
SIDES = ("left", "right")
sessions = threading.local()


def download(url):
    if not hasattr(sessions, "http"):
        sessions.http = requests.Session()
    for attempt in range(5):
        try:
            with sessions.http.get(url, timeout=(15, 90)) as response:
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=path.parent) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def fetch(cache, rel, digest, base=BASE):
    path = cache / rel
    if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
        return
    data = download(f"{base}/{rel}")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {rel}")
    replace(path, data)


def read_index(cache, repo=REPO, revision=REVISION):
    path = cache / "blobs.json"
    info = json.loads(path.read_bytes()) if path.exists() else None
    if info is None or info["sha"] != revision:
        url = (
            f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"
        )
        info = json.loads(download(url))
        if info["sha"] != revision:
            raise ValueError("Unexpected dataset revision")
        replace(path, json.dumps(info).encode())
    return {f["rfilename"]: f["lfs"]["sha256"] for f in info["siblings"] if "lfs" in f}


def probe(path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,width,height,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    stream = json.loads(subprocess.check_output(command))["streams"][0]
    if stream["avg_frame_rate"] != "15/1" or stream["nb_frames"] != "184":
        raise ValueError(f"Unexpected video timebase in {path}")
    return {"width": stream["width"], "height": stream["height"], "fps": 15}


def group_scenes(manifest):
    images = {r["pair_id"]: r["scene_id"] for r in manifest}
    grouped = {}
    for family in json.loads(FAMILIES.read_text()):
        canonical = min(images[p] for p in family)
        grouped.update({images[p]: canonical for p in family})
    return [
        {"pair_id": pid, "scene_id": digest, "group_id": grouped.get(digest, digest)}
        for pid, digest in images.items()
    ]


def prepare(cache):
    hashes = read_index(cache)
    fetch(cache, "bench.jsonl", BENCH_SHA)
    rows = [
        json.loads(line) for line in (cache / "bench.jsonl").read_text().splitlines()
    ]
    manifest = []
    clips = []
    labels = []
    for row in rows:
        if (len(row["actions"]), row["frames_per_action"], row["num_frames"]) != (
            23,
            8,
            184,
        ):
            raise ValueError(f"Unexpected command timeline in {row['pair_id']}")
        pair = {
            k: row[k]
            for k in (
                "pair_id",
                "actions",
                "frames_per_action",
                "num_frames",
                "trajectory_group",
                "trajectory_family",
                "style",
                "input_image",
            )
        }
        image_hash = hashes[row["input_image"]]
        pair["scene_id"] = image_hash
        for side in SIDES:
            video = row[side]["video"]
            pair[side] = video
            clips.append(
                {
                    "pair_id": row["pair_id"],
                    "scene_id": image_hash,
                    "side": side,
                    "video": video,
                }
            )
        manifest.append(pair)
        labels.append({"pair_id": row["pair_id"], **row["label"]})

    groups = group_scenes(manifest)
    if (len(rows), len({g["group_id"] for g in groups})) != (760, 533):
        raise ValueError("Unexpected cohort size")

    videos = [c["video"] for c in clips]
    sources = [r["input_image"] for r in rows]
    paths = videos + sources
    with ThreadPoolExecutor(max_workers=16) as pool:
        for n, _ in enumerate(
            pool.map(lambda rel: fetch(cache, rel, hashes[rel]), paths), 1
        ):
            if n % 200 == 0:
                print(f"Verified {n}/{len(paths)} media files", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        streams = dict(zip(videos, pool.map(lambda rel: probe(cache / rel), videos)))
    metadata = []
    for row in rows:
        rec = {"pair_id": row["pair_id"]}
        for side in SIDES:
            rec[side] = {"model": row[side]["model"], **streams[row[side]["video"]]}
        metadata.append(rec)

    for name, entries in (
        ("clips", clips),
        ("manifest", manifest),
        ("scene_groups", groups),
        ("metadata", metadata),
        ("labels", labels),
    ):
        content = "".join(json.dumps(item) + "\n" for item in entries)
        replace(cache / (name + ".jsonl"), content.encode())
    print(
        f"Verified {len(videos)} videos and wrote manifests for {len(rows)} pairs in {cache}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
