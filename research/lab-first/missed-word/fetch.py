"""Read only selected entries from the six-part indexed EvalMuse release."""

import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

LIMIT = 10 * 1024**3
TOTAL = 5 * LIMIT + 826527370


class Tail(io.BytesIO):
    def __init__(self, raw):
        super().__init__(raw)
        self.start = TOTAL - len(raw)

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.start
        return super().seek(offset, whence) + self.start

    def tell(self):
        return super().tell() + self.start


BASE = "https://huggingface.co/datasets/DY-Evalab/EvalMuse/resolve/fd2087b4bde6486ee1358a4ee546e3ee6c1860a6/images.zip.part-a"


def download(left, count):
    buf = bytearray()
    while count:
        shard, offset = divmod(left, LIMIT)
        length = min(count, LIMIT - offset)
        url = BASE + chr(ord("a") + shard)
        for attempt in range(4):
            try:
                r = requests.get(
                    url,
                    headers={"Range": f"bytes={offset}-{offset + length - 1}"},
                    timeout=40,
                )
                assert r.status_code == 206 and len(r.content) == length
                break
            except (requests.RequestException, AssertionError) as exc:
                if attempt == 3:
                    raise RuntimeError(type(exc).__name__) from None
                time.sleep(attempt)
        buf.extend(r.content)
        left += length
        count -= length
    return bytes(buf)


def main():
    tail = Path("zip-tail")
    if not tail.exists():
        tail.write_bytes(download(TOTAL - 14527370, 14527370))
    with zipfile.ZipFile(Tail(tail.read_bytes())) as z:
        info = {v.filename: v for v in z.infolist()}
    dest = Path("images")
    dest.mkdir(exist_ok=True)

    def one(row):
        m = info["dataset/images/" + row["path"]]
        path = dest / (row["id"] + ".png")
        if path.exists():
            raw = path.read_bytes()
        else:
            data = download(m.header_offset, 256 + m.compress_size)
            name, extra = struct.unpack_from("<HH", data, 26)
            at = 30 + name + extra
            assert at <= 256 and data[:4] == b"PK\x03\x04"
            payload = data[at : at + m.compress_size]
            raw = zlib.decompress(payload, -15) if m.compress_type == 8 else payload
        assert len(raw) == m.file_size and zlib.crc32(raw) == m.CRC
        if not path.exists():
            temp = path.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(path)
        return row["id"], hashlib.sha256(raw).hexdigest()

    rows = [json.loads(k) for k in Path("manifest.jsonl").read_text().splitlines()]
    hashes = {}
    with ThreadPoolExecutor(12) as pool:
        for i, (key, sha) in enumerate(pool.map(one, rows), 1):
            hashes[key] = sha
            if i % 24 == 0:
                print(i, flush=True)
    path = Path("image_hashes.json")
    if path.exists():
        assert hashes == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
