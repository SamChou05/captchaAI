"""Read selected files from the published Interaction2Code archive."""

import hashlib
import json
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://drive.usercontent.google.com/download?id=1mxBtlTBEQiEUyr_CnEBAVa3jBSPaDFwL&export=download&confirm=t"
DIRECTORY_START = 2558287286
TOTAL = 2562543984
GIT = "https://raw.githubusercontent.com/WebPAI/Interaction2Code/29d8af1572888d33b028ef001dc8452f9e88497b/"
CACHE = Path("data")
thread = threading.local()


def get(url, left=None, size=None):
    headers = {} if size is None else {"Range": f"bytes={left}-{left + size - 1}"}
    if not hasattr(thread, "http"):
        thread.http = requests.Session()
    for attempt in range(4):
        try:
            with thread.http.get(url, headers=headers, timeout=35, stream=True) as r:
                r.raise_for_status()
                if size is not None:
                    assert r.status_code == 206
                raw = r.content
                assert size is None or len(raw) == size
                return raw
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def directory():
    path = Path("directory.bin")
    if not path.exists():
        path.write_bytes(get(URL, DIRECTORY_START, TOTAL - DIRECTORY_START))
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "8bc3cabbc19b0421db539c38bbd55577678d2f7a7a7edea653849863d89596ea"
    )
    records = {}
    for f in zipfile.ZipFile(path).infolist():
        f.header_offset += DIRECTORY_START
        if f.filename.startswith("dataset/") and not f.filename.endswith("/"):
            records[f.filename.removeprefix("dataset/")] = f
    return records


def fetch(files):
    index = directory()
    chosen = sorted(set(files), key=lambda k: index[k].header_offset)
    groups = []
    for k in chosen:
        info = index[k]
        path = CACHE / k
        if path.exists() and zlib.crc32(path.read_bytes()) == info.CRC:
            continue
        start = info.header_offset
        end = start + info.compress_size + 512
        if groups and start - groups[-1][1] < 64_000:
            groups[-1][1] = end
            groups[-1][2].append(k)
        else:
            groups.append([start, end, [k]])
    print(
        "files",
        len(chosen),
        "ranges",
        len(groups),
        "bytes",
        sum(g[1] - g[0] for g in groups),
        flush=True,
    )

    def one(group):
        start, end, keys = group
        raw = get(URL, start, end - start)
        for k in keys:
            info = index[k]
            off = info.header_offset - start
            n, m = struct.unpack_from("<HH", raw, off + 26)
            begin = off + 30 + n + m
            payload = raw[begin : begin + info.compress_size]
            data = zlib.decompress(payload, -15) if info.compress_type == 8 else payload
            assert zlib.crc32(data) == info.CRC and len(data) == info.file_size
            path = CACHE / k
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(one, groups)):
            if i % 50 == 0:
                print(i, flush=True)


def annotations():
    paths = [
        f"human_evaluation/{kind}/{kind}_{prompt}_prompt_gemini.json"
        for kind, prompt in [
            ("compare", "mark"),
            ("failure", "direct"),
            ("failure", "mark"),
        ]
    ]

    def one(p):
        dst = Path("labels") / Path(p).name
        if not dst.exists():
            data = get(GIT + p)
            json.loads(data)
            dst.write_bytes(data)

    Path("labels").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, paths))


if __name__ == "__main__":
    annotations()
    fetch([f"{i}/action.json" for i in range(1, 128)])
