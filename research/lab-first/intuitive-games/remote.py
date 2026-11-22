"""Read particular members of the public Zenodo simulation archive using checked byte ranges."""

import struct
from pathlib import Path
from zipfile import ZipFile

import requests

URL = "https://zenodo.org/api/records/21348139/files/model-data-paper.zip/content"
SIZE = 508191410
START = 507747937


def read_range(start, end):
    r = requests.get(
        URL,
        params={"slice": f"{start}-{end}"},
        headers={"Range": f"bytes={start}-{end}"},
        timeout=80,
    )
    assert (
        r.status_code == 206
        and r.headers["content-range"] == f"bytes {start}-{end}/{SIZE}"
    )
    return r.content


def index():
    path = Path("central")
    if not path.exists():
        path.write_bytes(read_range(START, SIZE - 1))
    return ZipFile(path)


def retrieve(z, name):
    import zlib

    entry = z.getinfo(name)
    off = entry.header_offset + START
    v = read_range(off, min(START - 1, off + entry.compress_size + 512))
    assert v[:4] == b"PK\x03\x04"
    n, e = struct.unpack_from("<HH", v, 26)
    assert v[30 : 30 + n].decode() == name
    start = 30 + n + e
    data = v[start : start + entry.compress_size]
    if entry.compress_type == 8:
        data = zlib.decompress(data, -15)
    assert len(data) == entry.file_size and zlib.crc32(data) == entry.CRC
    p = Path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def main():
    import hashlib
    import json

    from extract import REV, UP

    with index() as z:
        for path, expected in json.loads(Path("sources.json").read_text()).items():
            dest = Path(path)
            if not dest.is_file():
                if dest.is_relative_to(UP):
                    file = dest.relative_to(UP)
                    url = f"https://raw.githubusercontent.com/collinskatie/intuitive-game-reasoning/{REV}/{file}"
                    response = requests.get(url, timeout=80)
                    response.raise_for_status()
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(response.content)
                else:
                    retrieve(z, path)
            with dest.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected, path


if __name__ == "__main__":
    main()
