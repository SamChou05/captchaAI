"""Fetch only selected JPEG entries from the public OPA zip and COCO originals."""

import io
import struct
import tempfile
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from assets import CACHE, path
from index import get_range
from sample import load

URL = "https://huggingface.co/datasets/inpaint-context/opa-fix/resolve/22f025878b183593d142276b86d6f7f606ad9c1f/opa.zip"
SIZE = 4080822412


def directory():
    cache = CACHE / "zipdir"
    if cache.exists():
        return cache.read_bytes()
    end = get_range(URL, SIZE - 128, SIZE - 1)
    start = struct.unpack_from("<I", end, end.rfind(b"PK\x05\x06") + 16)[0]
    assert SIZE - start < 10_000_000
    data = get_range(URL, start, SIZE - 1)
    cache.write_bytes(data)
    return data


def unpack(info):
    pos = info.header_offset
    data = get_range(URL, pos, min(pos + info.compress_size + 512, SIZE - 1))
    assert data[:4] == b"PK\x03\x04"
    start = 30 + sum(struct.unpack_from("<HH", data, 26))
    assert start <= 512
    payload = data[start : start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    assert zlib.crc32(payload) == info.CRC
    return payload


def encode(payload):
    # Match the Hugging Face viewer's default JPEG transcoding.
    stream = io.BytesIO()
    with Image.open(io.BytesIO(payload)) as im:
        im.save(stream, format="JPEG")
    return stream.getvalue()


def background(idx):
    for split in ["train", "val"]:
        url = f"https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{int(idx):012}.jpg"
        r = requests.get(url, timeout=25)
        if r.ok:
            return r.content
    raise ValueError(idx)


def main():
    tail = directory()
    with tempfile.TemporaryFile() as temp:
        temp.seek(SIZE - len(tail))
        temp.write(tail)
        with zipfile.ZipFile(temp) as zipped:
            index = {s.filename: s for s in zipped.infolist()}
    files = {}
    for split in ["test", "train", "singles"]:
        for pair in load(split):
            for item in pair:
                files[path(item, "image")] = index["opa/" + item["name"]]
                files[path(item, "background")] = item["bg"]

    def one(kv):
        file, info = kv
        if file.exists():
            return
        src = background(info) if isinstance(info, str) else unpack(info)
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(encode(src))

    with ThreadPoolExecutor(7) as pool:
        list(pool.map(one, files.items()))


if __name__ == "__main__":
    main()
