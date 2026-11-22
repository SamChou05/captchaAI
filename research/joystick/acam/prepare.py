"""Fetch ACaM's synthetic test questions and extract optical flow."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow.extract import WIDTH, slot
from source.prepare import fetch

from cohort import table

BASE = "https://huggingface.co/datasets/Yuwen2024/ACaM-Bench/resolve/416a728dba34db8a51079c7ee4465276f8236f21"
TABLE = "syn_video_test.jsonl"
TABLE_SHA = "5cb9563d2b3cc9349dffd202ba23a3ac58a29416dbf398abf6d5a410172b7e30"
ZIP_SHA = "4e5e5679790566071db122446a762323783a7f630469e13527d20cc8da992f37"
ZIP_SIZE = 3234230569


def download_archive(path):
    def valid(file):
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == ZIP_SHA

    if path.exists() and valid(path):
        return
    chunk = 16 * 1024 * 1024
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        archive = Path(temp) / "download"
        with archive.open("w+b") as out:
            out.truncate(ZIP_SIZE)

            def get(start):
                end = min(start + chunk, ZIP_SIZE) - 1
                url = f"{BASE}/syn_videos.zip?part={start}"
                with requests.get(
                    url, headers={"Range": f"bytes={start}-{end}"}, timeout=90
                ) as resp:
                    resp.raise_for_status()
                    if (
                        resp.headers["Content-Range"]
                        != f"bytes {start}-{end}/{ZIP_SIZE}"
                    ):
                        raise ValueError(f"Invalid byte range for {start}")
                    os.pwrite(out.fileno(), resp.content, start)

            with ThreadPoolExecutor(12) as pool:
                list(pool.map(get, range(0, ZIP_SIZE, chunk)))
        if not valid(archive):
            raise ValueError("Incorrect synthetic archive SHA-256")
        archive.replace(path)


def measure(task):
    index, path = task
    cv2.setNumThreads(1)
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    count = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS)
    slots = math.floor(count / fps * 15 / 8)
    offsets = (0, 3, 7)
    indices = [[round((j * 8 + k) * fps / 15) for k in offsets] for j in range(slots)]
    need = {v for span in indices for v in span}
    frames = {}
    try:
        for k in range(count):
            if not video.grab():
                count = k
                break
            if k in need or k < 14:
                ok, im = video.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {k} of {path}")
                height, width = im.shape[:2]
                reduced = cv2.resize(
                    im,
                    (WIDTH, round(height * WIDTH / width)),
                    interpolation=cv2.INTER_AREA,
                )
                frames[k] = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
    finally:
        video.release()
    spans = [span for span in indices if span[-1] < count]
    if not spans:
        spans = [[round((count - 1) * k / 7) for k in offsets]]
    values = []
    for times in spans:
        view = {k: frames[t] for k, t in zip(offsets, times)}
        values.append(slot(view, "forward")[0])
    return {
        "id": index,
        "nframes": count,
        "fps": fps,
        "shape": [width, height],
        "slots": np.array(values).round(6).tolist(),
    }


def main(directory):
    fetch(directory, TABLE, TABLE_SHA, BASE)
    archive = directory / "syn.zip"
    download_archive(archive)
    questions = table(directory / TABLE)
    files = [r["image"] for r in questions]
    with zipfile.ZipFile(archive) as z:
        z.extractall(directory, files)
    tasks = [(i, directory / path) for i, path in enumerate(files)]
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(measure, tasks))
    with (directory / "flow.jsonl").open("w") as out:
        for row in data:
            print(json.dumps(row, allow_nan=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
