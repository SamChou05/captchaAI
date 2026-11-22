"""Read selected JPEG members through standard HTTP byte ranges."""

import hashlib
import json
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import requests

URL = json.loads(Path("links.json").read_text())["images.zip"]
SIZE = 46019272581


def read(start, count):
    if count <= 0:
        return b""
    for _ in range(3):
        try:
            with requests.get(
                URL,
                headers={
                    "Accept-Encoding": "identity",
                    "Range": f"bytes={start}-{start + count - 1}",
                },
                timeout=75,
                stream=True,
            ) as resp:
                if resp.status_code != 206:
                    continue
                blob = resp.content
                if len(blob) == count:
                    return blob
        except requests.RequestException:
            continue
    raise RuntimeError("Could not read archive range")


def table():
    path = Path("central.bin")
    if not path.exists():
        last = read(SIZE - 65536, 65536)
        idx = last.rfind(b"PK\x06\x06")
        assert idx >= 0
        size, off = struct.unpack_from("<QQ", last, idx + 40)
        print("central", size, off, flush=True)
        path.write_bytes(read(off, SIZE - off))
    body = path.read_bytes()
    assert (
        hashlib.sha256(body).hexdigest()
        == "4edbd35eca50f06fe7b61a423306fbab3d65dca53932ead9883fc808fb7f1c99"
    )
    with tempfile.TemporaryFile() as handle:
        handle.seek(SIZE - len(body))
        handle.write(body)
        z = ZipFile(handle)
        refs = {}
        for info in z.infolist():
            name = Path(info.filename).name
            if not name.endswith(".jpg"):
                continue
            assert name not in refs
            refs[name] = info
    return refs


def fetch(info):
    dst = Path("images") / Path(info.filename).name
    if dst.is_file() and zlib.crc32(dst.read_bytes()) == info.CRC:
        return
    blob = read(info.header_offset, info.compress_size + 1024)
    assert blob[:4] == b"PK\x03\x04"
    name, xtra = struct.unpack_from("<HH", blob, 26)
    pos = 30 + name + xtra
    data = blob[pos : pos + info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
    dst.write_bytes(data)


if __name__ == "__main__":
    catalog = table()
    print(len(catalog), flush=True)
    Path("images").mkdir(exist_ok=True)
    wanted = Path("wanted.json")
    names = json.loads(wanted.read_text())
    print(len(names), "files", sum(catalog[k].file_size for k in names), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, [catalog[k] for k in names]))
