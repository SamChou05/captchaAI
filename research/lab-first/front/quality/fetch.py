"""Read the public preference release, keeping only geometry choices for single objects."""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(os.environ.get("MESH_CACHE", "/private/tmp/lab-first/mesh-quality"))
HERE = Path(__file__).resolve().parent
dataset = "Rapidata/image-to-3d-single-object-human-feedback-benchmark"
rev = "708fc404ff9de5b3b05974c526c59f43ff15c595"
base = f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/"
info = f"https://huggingface.co/api/datasets/{dataset}/tree/{rev}/data"
session = threading.local()


def code(url):
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def get(url, name, sha=None):
    dest = ROOT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (
        sha is None or hashlib.sha256(dest.read_bytes()).hexdigest() == sha
    ):
        return dest
    if not hasattr(session, "http"):
        session.http = requests.Session()
    for k in range(4):
        try:
            r = session.http.get(url, timeout=45)
            r.raise_for_status()
            assert sha is None or hashlib.sha256(r.content).hexdigest() == sha
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            break
        except Exception:
            if k == 3:
                raise
            time.sleep(k + 1)
    return dest


def many(items):
    with ThreadPoolExecutor(max_workers=12) as ex:
        return list(ex.map(lambda item: get(*item), items))


def load():
    import pyarrow.parquet as pq

    files = json.loads(get(info, "files.json").read_text())
    paths = many([(base + f["path"], f["path"], f["lfs"]["oid"]) for f in files])
    rows = []
    fields = [
        "input_image",
        "prompt_tags",
        "video1",
        "video2",
        "model1",
        "model2",
        "detailed_results_geometry",
    ]
    for path in paths:
        for r in pq.read_table(path, columns=fields).to_pylist():
            if r["detailed_results_geometry"] and "core-single" in r["prompt_tags"]:
                votes = json.loads(r.pop("detailed_results_geometry"))
                if not votes:
                    continue
                assert all(v["votedFor"] in ("A", "B") for v in votes)
                r["votes"] = [int(v["votedFor"] == "A") for v in votes]
                r["id"] = code(r["input_image"])
                rows.append(r)
    return rows


MODELS = ["Hi3D v3.0", "Meshy v7.1", "Meshy v7", "Tripo H3.1"]


def selected():
    return dict(
        s.split(" ", 1) for s in (HERE / "household.txt").read_text().splitlines()
    )


def prepare():
    keep = selected()
    urls = {}
    for r in load():
        key = r["id"]
        if key not in keep:
            continue
        urls["inputs/" + key + ".png"] = r["input_image"]
        for i in ("1", "2"):
            name = r["model" + i]
            if name in MODELS:
                target = "videos/" + key + "_" + str(MODELS.index(name)) + ".mp4"
                assert urls.get(target, r["video" + i]) == r["video" + i]
                urls[target] = r["video" + i]
    assert len(urls) == len(keep) * 5
    paths = many([(url, path) for path, url in urls.items()])
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    assert (
        h.hexdigest()
        == "17b55dbf5167c3c2d3670d18e77bfb349bd3b27f9f1360cb3d44753ec11fa5bb"
    )
    return [p for p in paths if p.suffix == ".mp4"]


POSITIONS = [0, 16, 32, 48, 60, 120, 180]


def extract(path):
    import cv2

    out = ROOT / "frames" / path.stem
    if (out / "180.png").exists():
        return
    out.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    assert (
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 240
        and cap.get(cv2.CAP_PROP_FPS) == 24
    )
    for i in range(181):
        assert cap.grab()
        if i in POSITIONS:
            ok, frame = cap.retrieve()
            assert ok
            im = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
            assert cv2.imwrite(str(out / (str(i) + ".png")), im)
    cap.release()


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    clips = prepare()
    with ThreadPoolExecutor(6) as jobs:
        out = list(jobs.map(extract, clips))
        print(len(out))
