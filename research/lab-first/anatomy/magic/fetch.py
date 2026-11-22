"""Recover public MagicData labels and optional JPEGs using checked HTTP ranges."""

import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = "https://huggingface.co/datasets/wj-inf/MagicData340k/resolve/e0068e76e2e5a39ea9e8c0e99d0bc16165b10d58/"
WORK = Path(".work")
LOCAL = threading.local()
TEST_SUM = "bb82a09924864b61c33245ee09dffa690e6112c100a5bf75256790439350aab9"
PROMPT_SUM = "60a17e1322794114019e27d23153acb298e438eacc0423be27310bf1d9a74eb5"
TRAIN_SUM = "6a930f4cecaec290c2660c7e2ffdddd9769a55b42543156a75118c41a32150e0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get(name, start=None, length=None):
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        retries = Retry(
            total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
        )
        LOCAL.http.mount("https://", HTTPAdapter(max_retries=retries))
    headers = {}
    if start is not None:
        span = f"{start}-{start + length - 1}"
        headers["Range"] = f"bytes={span}"
    with LOCAL.http.get(
        ROOT + name, headers=headers, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        if start is None:
            return response.content
        if response.status_code != 206 or not response.headers[
            "Content-Range"
        ].startswith(f"bytes {span}/"):
            raise ValueError("Expected partial response for " + name)
        return response.raw.read(length)


def labels(split, digest):
    dest = WORK / (split + ".jsonl")
    data = (
        dest.read_bytes()
        if dest.exists()
        else get("magic_mirror_data_" + split + ".jsonl")
    )
    assert sha(data) == digest, split
    if not dest.exists():
        dest.write_bytes(data)
    return dest


def image(row):
    dest = WORK / "candidates" / row["file"]
    if dest.exists():
        assert sha(dest.read_bytes()) == row["sha"], row["name"]
        return
    shard = row["name"].split("/")[0] + ".tar"
    data = get(shard, row["offset"], row["length"] + 512)
    assert data.startswith(row["name"].encode() + b"\x00")
    jpeg = data[512:]
    assert len(jpeg) == row["length"] and sha(jpeg) == row["sha"], row["name"]
    dest.write_bytes(jpeg)


def template(test):
    raw = get("magic_mirror_data_test_r1.jsonl", 0, 32768)
    row = json.loads(raw.splitlines()[0])
    name = row["images"][0].removeprefix("./")
    text = row["query"].replace(test[name]["prompt_ori"], "{input_prompt}")
    assert sha(text.encode()) == PROMPT_SUM
    (WORK / "prompt.txt").write_text(text)


def norm(row):
    return " ".join(re.findall(r"\w+", row["prompt_ori"].casefold()))


def audit(rows, test):
    train = labels("train", TRAIN_SUM)
    pairs = set()
    seen = {r["name"] for r in rows}
    for item in map(json.loads, train.open()):
        pairs.add((item["data_source"], norm(item)))
        assert item["images"] not in seen
    ever = {p for _, p in pairs}
    for r in rows:
        p = norm(test[r["name"]])
        assert (r["source"], p) not in pairs and r["exposed"] == (p in ever)
    cot = get("data_unreason_detail_label_re_sharegpt.jsonl")
    assert (
        sha(cot) == "bd52ac401de64bf954d01543f625aed0ed506de90fe39fe630300192b94627d3"
    )
    assert seen.isdisjoint(r["images"].removeprefix("./") for r in json.loads(cot))
    print(f"Verified train exposure for {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--audit-train", action="store_true")
    args = parser.parse_args()
    rows = json.loads(Path("cohort.json").read_text())
    WORK.mkdir(exist_ok=True)
    test_file = labels("test", TEST_SUM)
    test = {r["images"]: r for r in map(json.loads, test_file.open())}
    assert len(rows) == len({norm(test[r["name"]]) for r in rows}) == 227
    assert len({r["sha"] for r in rows}) == 227
    assert all(test[r["name"]]["data_source"] == r["source"] for r in rows)
    print("Verified official test labels")
    if args.audit_train:
        audit(rows, test)
    if args.images:
        template(test)
        (WORK / "candidates").mkdir(exist_ok=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(image, rows))
        print("Verified prompt template and 227 original JPEG checksums")


if __name__ == "__main__":
    main()
