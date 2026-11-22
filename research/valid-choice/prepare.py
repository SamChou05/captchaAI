"""Prepare the eight-option similarity reanalysis from public research data."""

import argparse
import csv
import hashlib
import io
import json
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

RANK_URL = "https://osf.io/download/zg9hx/"
RANK_SHA = "f7a2d764e9904ec4146de0dd70028aae41c7ce37639d66eeb349f706419dab99"
LANCE = "hf://datasets/lance-format/imagenet-1k-val-lance/data/validation.lance"
CLIP_SHA = "59e33ab7a684ee3e8693671822e829648ae56364dd60ea66aa9901a3697d0967"
DINO_REPO = "Leonardo6/dinov3-imagenet"
DINO_REV = "3bca25a65761c2c87dd55c8879323ea323b82f92"
LOCAL = threading.local()


def download(url, path, sha):
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    response = LOCAL.session.get(url, timeout=150)
    response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest() == sha
    path.write_bytes(response.content)


def rankings(path):
    query, choices, subjects, source, rank, ms, timestamp = [], [], {}, [], [], [], []
    with zipfile.ZipFile(path) as z:
        table = io.StringIO(z.read("stimuli.txt").decode())
        images = list(csv.DictReader(table, delimiter="|"))
        files = [r["filepath"] for r in images]
        _, cls = np.unique([r["wordnet_id"] for r in images], return_inverse=True)
        lookup = {name: i for i, name in enumerate(files)}
        units = sorted(
            n for n in z.namelist() if re.fullmatch(r"(train|test)/unit_\d+\.json", n)
        )
        for phase in ("train", "test"):
            for filename in units:
                if not filename.startswith(phase):
                    continue
                for session in json.loads(z.read(filename))["data"]:
                    user = subjects.setdefault(session["anonymous_id"], len(subjects))
                    protocol = int(re.search(r"\d+", session["protocol"])[0])
                    for event in session["subunits"]:
                        assert event["kind"] == "rank:8rank2"
                        fields = {row["kind"]: row for row in event["interactions"]}
                        q = lookup[fields["content:query"]["detail"]]
                        options = [
                            lookup[fields[f"content:reference_{k}"]["detail"]]
                            for k in range(8)
                        ]
                        if len({q, *options}) != 9:
                            continue
                        n = np.count_nonzero(cls[options] == cls[q])
                        if n != 8 and not (n == 2 and protocol in (126, 127)):
                            continue
                        first = fields["behavior:rank_0"]
                        assert (
                            first["time_begin"]
                            == fields["behavior:rank_1"]["time_begin"]
                        )
                        time = datetime.fromisoformat(
                            first["time_begin"]
                        ) - datetime.fromisoformat(event["time_begin"])
                        query.append(q)
                        choices.append(options)
                        rank.append(options.index(lookup[first["detail"]]))
                        source.append(
                            (
                                protocol,
                                user,
                                session["unit_id"],
                                event["position"],
                                session["grade"],
                            )
                        )
                        ms.append(event["response_time_ms"])
                        timestamp.append(time.total_seconds())
    assert len(images) == 50000 and len(query) == 49165 + 49114 + 32453
    image_ids = np.array([int(Path(name).stem.split("_")[-1]) - 1 for name in files])
    return {
        "classes": cls,
        "image_ids": image_ids,
        "query": query,
        "options": choices,
        "rank": rank,
        "source": source,
        "rt_ms": ms,
        "rank_timestamp_s": timestamp,
    }


def openclip(cache, data):
    path = cache / "imagenet_clip.npy"
    if path.exists():
        f = np.load(path)
    else:
        import lance

        ds = lance.dataset(LANCE, version=4)
        t = ds.to_table(columns=["id", "label", "image_emb"])
        assert np.array_equal(t["id"].to_numpy(), np.arange(50000))
        assert np.array_equal(t["label"].to_numpy()[data["image_ids"]], data["classes"])
        vec = t["image_emb"].combine_chunks().values.to_numpy().reshape(50000, 512)
        f = vec[data["image_ids"]]
    assert hashlib.sha256(f.tobytes()).hexdigest() == CLIP_SHA
    if not path.exists():
        np.save(path, f)


def dino(cache, data):
    folder = cache / "dino3files"
    folder.mkdir(exist_ok=True)
    url = f"https://huggingface.co/api/datasets/{DINO_REPO}/revision/{DINO_REV}?blobs=true"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    files = [
        r
        for r in response.json()["siblings"]
        if r["rfilename"].startswith("imagenet_val/")
    ]
    assert len(files) == 1000

    def fetch(meta):
        name = meta["rfilename"]
        path = folder / Path(name).name
        url = f"https://huggingface.co/datasets/{DINO_REPO}/resolve/{DINO_REV}/{name}"
        download(url, path, meta["lfs"]["sha256"])
        return path

    features = {}
    with ThreadPoolExecutor(8) as pool:
        for path in pool.map(fetch, files):
            with np.load(path) as raw:
                for name, feature in zip(
                    raw["filenames"], raw["features"], strict=True
                ):
                    features[int(Path(str(name)).stem.split("_")[-1]) - 1] = feature
    assert len(features) == 50000
    f = np.stack([features[i] for i in data["image_ids"]])
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    np.save(cache / "imagenet_dino3.npy", f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    directory = parser.parse_args().cache
    directory.mkdir(exist_ok=True, parents=True)
    archive = directory / "ilsvrc2012_val_hsj_v0.3.1.zip"
    download(RANK_URL, archive, RANK_SHA)
    data = rankings(archive)
    np.savez_compressed(directory / "rankings.npz", **data)
    openclip(directory, data)
    dino(directory, data)
