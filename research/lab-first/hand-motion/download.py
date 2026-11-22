"""Read the 141 SSv2 source videos by row and verify their original SHA-256 hashes."""

import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from urllib3.util.retry import Retry

REV = "86851581ad645fbce86488d474604ea2021ab3cc"


def fetch(row):
    path = Path("videos", row["video"] + ".webm")
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
        return
    with requests.Session() as s:
        s.mount(
            "https://",
            requests.adapters.HTTPAdapter(
                max_retries=Retry(
                    total=5,
                    backoff_factor=5,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        params = {
            "dataset": "jxie/something_something_v2",
            "config": "default",
            "split": "train",
            "offset": row["offset"],
            "length": 1,
        }
        result = s.get(
            "https://datasets-server.huggingface.co/rows", params=params, timeout=45
        )
        result.raise_for_status()
        url = result.json()["rows"][0]["row"]["video"]["src"]
        assert REV in url
        video = s.get(url, timeout=45)
        video.raise_for_status()
        assert hashlib.sha256(video.content).hexdigest() == row["sha256"], row["video"]
        path.write_bytes(video.content)


def read_frames(video):
    import cv2

    cap = cv2.VideoCapture(f"videos/{video}.webm")
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 12) < 0.1
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        # OpenCV 5 on macOS leaves the last pixel column uninitialized
        # when converting odd-width VP9 frames to BGR.
        if image.shape[1] % 2:
            image[:, -1] = image[:, -2]
        frames.append(image)
    cap.release()
    return frames


if __name__ == "__main__":
    with open("manifest.csv") as f:
        sources = {r["video"]: r for r in csv.DictReader(f)}
    Path("videos").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, sources.values()))
