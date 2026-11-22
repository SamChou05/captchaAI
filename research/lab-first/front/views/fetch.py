"""Fetch selected Parquet columns by range instead of downloading 8.18 GB."""

import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

REPO = "kopetri/human_viewpoint_preferences"
REV = "8c61d49b5383552ba6992df6d7da54f3465a7f4c"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
API = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
INITIAL = {2, 4, 7, 8, 10, 14, 17, 22, 23, 26}
FOLLOWUP = {1, 5, 11, 13, 15, 16, 21, 25, 27}
FOLDERS = {Path("."): INITIAL, Path("replication"): FOLLOWUP}


def span(url, start, end):
    n = end - start + 1
    interval = f"{start}-{end}"
    raw = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "90",
            "--max-filesize",
            str(n),
            "-r",
            interval,
            f"{url}?r={interval}",
        ]
    )
    if len(raw) != n:
        raise ValueError((len(raw), n))
    return raw


def tables(spec, wanted=None):
    url = BASE + spec["rfilename"]
    size = spec["size"]
    start = size - 100000
    tail = span(url, start, size - 1)
    meta = pq.read_metadata(io.BytesIO(tail))
    with tempfile.TemporaryFile(dir=".") as temp:
        temp.write(b"PAR1")
        temp.seek(start)
        temp.write(tail)
        for block in range(meta.num_row_groups):
            if wanted is not None and block not in wanted:
                continue
            group = meta.row_group(block)
            cols = [group.column(j) for j in range(group.num_columns)]
            if wanted is None:
                cols = [
                    c
                    for c in cols
                    if c.path_in_schema.split(".")[0] not in ("image", "depth", "mask")
                ]
            else:
                cols = [c for c in cols if c.path_in_schema.startswith("image.")]
            lo = min(c.dictionary_page_offset or c.data_page_offset for c in cols)
            hi = max(
                (c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size
                for c in cols
            )
            data = span(url, lo, hi - 1)
            temp.seek(lo)
            temp.write(data)
            names = sorted({c.path_in_schema.split(".")[0] for c in cols})
            yield block, pq.ParquetFile(temp).read_row_group(block, columns=names)


def metadata(spec):
    path = Path("meta") / (Path(spec["rfilename"]).stem + ".jsonl")
    if path.exists():
        return
    classes = INITIAL | FOLLOWUP
    out = []
    for block, table in tables(spec):
        for offset, row in enumerate(table.to_pylist()):
            if row["category"] in classes:
                out.append(json.dumps({"block": block, "offset": offset, **row}) + "\n")
    path.write_text("".join(out))


def images(spec, selected):
    path = Path("meta") / (Path(spec["rfilename"]).stem + ".jsonl")
    wanted = {}
    for row in map(json.loads, path.read_text().splitlines()):
        key = (row["model_id"], row["camera_idx"])
        if key in selected and not selected[key].exists():
            wanted.setdefault(row["block"], {})[row["offset"]] = selected[key]
    if wanted:
        for block, table in tables(spec, wanted):
            for k, dest in wanted[block].items():
                dest.write_bytes(table["image"][k].as_py()["bytes"])


def main(mode):
    files = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "2", API]))["siblings"]
    specs = [s for s in files if s["rfilename"].endswith(".parquet")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        if mode == "meta":
            Path("meta").mkdir(exist_ok=True)
            list(pool.map(metadata, specs))
        elif mode == "images":
            chosen = {}
            for folder in FOLDERS:
                (folder / "images").mkdir(exist_ok=True)
                for r in map(json.loads, (folder / "sample.jsonl").read_text().splitlines()):
                    for c in r["cameras"]:
                        chosen[(r["mesh"], c)] = folder / "images" / f"{r['mesh']}_{c}.jpg"
            list(pool.map(lambda s: images(s, chosen), specs))
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
