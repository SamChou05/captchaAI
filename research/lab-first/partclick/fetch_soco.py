import hashlib
import json
import struct
import zipfile
import zlib
from pathlib import Path

import requests

from rangeio import Remote

BASE = "https://huggingface.co/datasets/GenIntelLab/SOCO/resolve/5efa4d02c7fefc62c52bb8a6b6d567012b58ba7b/"
CATEGORIES = {"teapot", "kettle", "kettle_electric"}


def main():
    labels = Path("soco.zip")
    if not labels.exists():
        resp = requests.get(BASE + "KeypointAnnotations.zip", timeout=40)
        resp.raise_for_status()
        labels.write_bytes(resp.content)
    assert (
        hashlib.sha256(labels.read_bytes()).hexdigest()
        == "6723e1d213d55b2ca33cdfcfbd19f4bf98f3803c5b5367ceca129b120ec4c1ee"
    )
    records = []
    with zipfile.ZipFile(labels) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json") or Path(name).parent.name not in CATEGORIES:
                continue
            item = json.loads(z.read(name))
            points = [
                p["pos"] for p in item["keypoints"] if p["name"] == "spout_center"
            ]
            if not points:
                continue
            assert len(points) == 1
            records.append(
                {
                    "id": Path(item["filename"][0]).stem,
                    "category": Path(name).parent.name,
                    "filename": item["filename"][0],
                    "target": points[0],
                    "box": item["bboxes"],
                }
            )
    assert len(records) == 116
    Path("soco.json").write_text(json.dumps(records))
    expected = {r["filename"] for r in records}
    if all(Path("photos", k).exists() for k in expected):
        return
    tree = requests.get(
        BASE.replace("/datasets/", "/api/datasets/")
        .replace("/resolve/", "/tree/")
        .rstrip("/")
    ).json()
    size = next(f["size"] for f in tree if f["path"] == "Images.zip")
    remote = Remote(BASE + "Images.zip", size)
    z = zipfile.ZipFile(remote)
    chosen = [p for p in z.infolist() if Path(p.filename).name in expected]
    assert len(chosen) == 116, (len(chosen), z.namelist()[:3])
    groups = []
    for f in sorted(chosen, key=lambda x: x.header_offset):
        offset = f.header_offset
        right = offset + f.compress_size + 512
        if groups and offset - groups[-1][1] < 256_000:
            groups[-1][1] = right
            groups[-1][2].append(f)
        else:
            groups.append([offset, right, [f]])
    dest = Path("photos")
    dest.mkdir(exist_ok=True)
    for left, right, files in groups:
        remote.seek(left)
        data = remote.read(right - left)
        for meta in files:
            offset = meta.header_offset - left
            n, m = struct.unpack_from("<HH", data, offset + 26)
            start = offset + 30 + n + m
            entry = data[start : start + meta.compress_size]
            if meta.compress_type == 8:
                entry = zlib.decompress(entry, -15)
            assert len(entry) == meta.file_size and zlib.crc32(entry) == meta.CRC
            (dest / Path(meta.filename).name).write_bytes(entry)
    print(remote.transferred)


if __name__ == "__main__":
    main()
