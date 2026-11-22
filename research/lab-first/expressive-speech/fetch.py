"""Fetch and verify E-VOC expressions only, including original annotation tables."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter

REPO = "wizzzzzzzzz/E-VOC"
REV = "5098f7f6234f4502df696987b4569f96738c3da6"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
META = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
tables = {
    "labels/Task1_Adv_Degree.csv": "e1.csv",
    "labels/Task5_Emotion.csv": "e5.csv",
    "labels/Task2_Emotion_Intensity.csv": "intensity/e2.csv",
}


def destination(name):
    if name in tables:
        return Path(tables[name])
    if name.endswith(".wav"):
        if name.startswith("data/task5_emotion/"):
            return Path("evoc") / name.removeprefix("data/task5_emotion/")
        if name.startswith("data/task2_emotion_intensity/gpt-4o-mini-tts/"):
            return Path("intensity/evoc") / name.removeprefix(
                "data/task2_emotion_intensity/"
            )
    return None


def valid(data, item):
    if len(data) != item["size"]:
        return False
    if "lfs" in item:
        return hashlib.sha256(data).hexdigest() == item["lfs"]["sha256"]
    blob = f"blob {len(data)}\0".encode() + data
    return hashlib.sha1(blob).hexdigest() == item["blobId"]


session = requests.Session()
session.mount("https://", HTTPAdapter(pool_maxsize=8))


def job(item):
    name = item["rfilename"]
    out = destination(name)
    if out.exists() and valid(out.read_bytes(), item):
        return
    for n in range(4):
        try:
            r = session.get(URL + name, timeout=30)
            r.raise_for_status()
            if not valid(r.content, item):
                raise ValueError(name)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(r.content)
            return
        except (ValueError, requests.RequestException):
            if n == 3:
                raise
            time.sleep(2**n)


if __name__ == "__main__":
    r = session.get(META, timeout=50)
    r.raise_for_status()
    files = r.json()["siblings"]
    tasks = [item for item in files if destination(item["rfilename"]) is not None]
    assert len(tasks) == 3603
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(job, tasks))
