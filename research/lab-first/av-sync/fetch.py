"""Fetch selected clips by byte range from the official stored zip archives."""

import hashlib
import io
import json
import struct
import subprocess
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/Guan123/SyncReward-Data/resolve/a7904b6d5901563ce4aad55d5daad4e601c58630/"
REV = "a7904b6d5901563ce4aad55d5daad4e601c58630"


def get(url, extent=None):
    cmd = ["curl", "-fsSL", "--retry", "2", "--max-time", "180"]
    if extent:
        start, end = extent
        cmd += ["--range", f"{start}-{end}", "--max-filesize", str(end - start + 1)]
    suffixes = ["?download=1", "?download=true", ""] if extent else [""]
    for suffix in suffixes:
        reply = subprocess.run(
            [*cmd, url + suffix], stdout=subprocess.PIPE, check=False
        )
        if reply.returncode == 0:
            data = reply.stdout
            break
    else:
        raise RuntimeError(url)
    if extent:
        assert len(data) == end - start + 1
    return data


def records(file):
    return list(map(json.loads, Path(file).read_text().splitlines()))


def choose(n):
    items = records("bench.jsonl")
    if n == -1:
        available = defaultdict(dict)
        mapping = {r["video_path"]: r["id"] for r in items}
        for r in records("annotations.jsonl"):
            if r["split"] == "train":
                continue
            key = r["video_path"]
            ident = mapping.get(
                key, "extra_" + hashlib.sha256(key.encode()).hexdigest()[:12]
            )
            available[r["uid"]][key] = {"id": ident}
        return {
            key: row
            for group in available.values()
            if len(group) == 2
            for key, row in group.items()
        }
    buckets = defaultdict(list)
    for r in items:
        buckets[r["model"]].append(r)
    counts = Counter(r["uid"] for r in items)
    picked = {}
    for group in buckets.values():
        ordered = sorted(
            group, key=lambda r: hashlib.sha256(r["video_path"].encode()).digest()
        )
        for i, r in enumerate(ordered):
            if i < n or counts[r["uid"]] > 1:
                picked[r["video_path"]] = dict(r, rank=i)
    return dict(
        sorted(picked.items(), key=lambda pair: (pair[1]["rank"], pair[1]["model"]))
    )


class Tail(io.BytesIO):
    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def tell(self):
        return super().tell() + self.start

    def seek(self, offset, whence=0):
        return (
            super().seek(offset - self.start if whence == 0 else offset, whence)
            + self.start
        )


def directory(item):
    archive, size = item
    cache = Path("directories") / (Path(archive).stem + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    start = size - 1500000
    data = get(BASE + archive, (start, size - 1))
    with zipfile.ZipFile(Tail(data, start)) as z:
        entries = z.infolist()
        assert entries[0].header_offset == 0
        end = z.start_dir
        result = {}
        for info in reversed(entries):
            assert info.compress_type == zipfile.ZIP_STORED
            lo = info.header_offset
            result[info.filename] = [archive, lo, end - 1, info.file_size, info.CRC]
            end = lo
    cache.write_text(json.dumps(result))
    return result


def download(task):
    name, (archive, lo, hi, size, crc) = task
    out = Path("clips") / (name + ".mp4")
    if out.exists() and out.stat().st_size == size:
        assert zlib.crc32(out.read_bytes()) == crc
        return
    data = get(BASE + archive, (lo, hi))
    assert data[:4] == b"PK\x03\x04"
    header = 30 + sum(struct.unpack_from("<HH", data, 26))
    video = data[header : header + size]
    assert zlib.crc32(video) == crc
    temp = out.with_suffix(".part")
    temp.write_bytes(video)
    temp.replace(out)


def main(n):
    for folder in ("directories", "clips"):
        Path(folder).mkdir(exist_ok=True)
    for filename, path in [
        ("bench.jsonl", "bench/syncreward_bench.jsonl"),
        ("annotations.jsonl", "annotations/annotations_80k.jsonl"),
        ("index.jsonl", "videos/index.jsonl"),
    ]:
        if n == 0 and filename == "index.jsonl":
            return
        if not Path(filename).exists():
            Path(filename).write_bytes(get(BASE + path))
    if not Path("synctree.json").exists():
        Path("synctree.json").write_bytes(
            get(
                "https://huggingface.co/api/datasets/Guan123/SyncReward-Data/revision/"
                + REV
                + "?blobs=true"
            )
        )
    chosen = choose(n)
    jobs = {r["zip"] for r in records("index.jsonl") if r["video_path"] in chosen}
    sizes = {
        r["rfilename"]: r["size"]
        for r in json.loads(Path("synctree.json").read_text())["siblings"]
    }
    with ThreadPoolExecutor(max_workers=8) as ex:
        content = {}
        for table in ex.map(directory, [(k, sizes[k]) for k in jobs]):
            content.update(table)
        tasks = [(r["id"], content[path]) for path, r in chosen.items()]
        print(len(tasks), sum(t[1][3] for t in tasks), flush=True)
        list(ex.map(download, tasks))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
