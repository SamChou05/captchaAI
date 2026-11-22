"""Index OPA labels and identifiers via parquet column range reads."""

import argparse
import csv
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import requests

from assets import CACHE, REV

BASE = "https://huggingface.co/datasets/gokaygokay/OPA_composite"
COLUMNS = ["image_filename", "category"]


def get_range(url, lo, hi):
    for attempt in range(4):
        try:
            r = requests.get(
                url + f"?chunk={lo}-{hi}",
                headers={"Range": f"bytes={lo}-{hi}"},
                timeout=(8, 25),
                stream=True,
            )
            r.raise_for_status()
            assert r.status_code == 206 and len(r.content) == hi - lo + 1
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1)


def prepare(tmp, row):
    url = BASE + "/resolve/" + REV + "/" + row["path"]
    size = row["size"]
    footer = get_range(url, size - 65536, size - 1)
    n = int.from_bytes(footer[-8:-4], "little") + 8
    if n > len(footer):
        footer = get_range(url, size - n, size - 1)
    tmp.write(b"PAR1")
    tmp.seek(size - len(footer))
    tmp.write(footer)
    return url, pq.ParquetFile(tmp)


def shard(row):
    name = row["path"].split("/")[-1]
    out = CACHE / (name + ".csv")
    if not out.exists():
        with tempfile.TemporaryFile() as tmp:
            url, table = prepare(tmp, row)
            ranges = []
            for j in range(table.num_row_groups):
                group = table.metadata.row_group(j)
                for k in range(group.num_columns):
                    col = group.column(k)
                    if col.path_in_schema in COLUMNS:
                        offset = (
                            col.dictionary_page_offset
                            if col.has_dictionary_page
                            else col.data_page_offset
                        )
                        ranges.append((offset, offset + col.total_compressed_size - 1))
            with ThreadPoolExecutor(3) as pool:
                chunks = pool.map(lambda z: get_range(url, *z), ranges)
                for (lo, hi), chunk in zip(ranges, chunks, strict=True):
                    tmp.seek(lo)
                    tmp.write(chunk)
            result = pq.ParquetFile(tmp).read(columns=COLUMNS).to_pylist()
        with out.open("w") as f:
            wr = csv.DictWriter(f, fieldnames=COLUMNS)
            wr.writeheader()
            wr.writerows(result)
        print(name, len(result), len(ranges), flush=True)
    with out.open() as f:
        return list(csv.DictReader(f))


def main(split):
    CACHE.mkdir(exist_ok=True)
    r = requests.get(
        f"https://huggingface.co/api/datasets/gokaygokay/OPA_composite/tree/{REV}/data",
        timeout=30,
    )
    r.raise_for_status()
    files = sorted(
        [x for x in r.json() if x["path"].startswith("data/" + split + "-")],
        key=lambda x: x["path"],
    )
    with ThreadPoolExecutor(4) as pool:
        sets = list(pool.map(shard, files))
    with (CACHE / (split + ".csv")).open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=COLUMNS)
        wr.writeheader()
        for data in sets:
            wr.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "test"])
    main(parser.parse_args().split)
