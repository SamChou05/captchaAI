"""Download pinned public inputs into the working directory and verify their checksums."""

import hashlib
import json
from pathlib import Path

import requests


def check(path, info):
    if not path.is_file() or path.stat().st_size != info["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == info["sha256"]


def fetch(name, info):
    p = Path(name)
    if check(p, info):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(p.suffix + ".part")
    block = 8 * 1024 * 1024 if "huggingface.co/" in info["url"] else info["bytes"]
    with part.open("wb") as out:
        for start in range(0, info["bytes"], block):
            end = min(start + block, info["bytes"]) - 1
            args = {}
            if info["bytes"] > block:
                args = {
                    "params": {"part": str(start)},
                    "headers": {"Range": f"bytes={start}-{end}"},
                }
            resp = requests.get(info["url"], timeout=120, **args)
            resp.raise_for_status()
            if len(resp.content) != end - start + 1:
                raise ValueError(f"Unexpected response size for {p}")
            out.write(resp.content)
    if not check(part, info):
        raise ValueError(f"Checksum mismatch for {p}")
    part.replace(p)


if __name__ == "__main__":
    for k, v in json.loads(Path("sources.json").read_text()).items():
        fetch(k, v)

    import pyarrow.parquet as pq

    dest = Path("images")
    dest.mkdir(exist_ok=True)
    for file in Path("ds/cartoons").glob("*.parquet"):
        for row in pq.read_table(file).to_pylist():
            r = row["image"]
            (dest / Path(r["path"]).name).write_bytes(r["bytes"])
