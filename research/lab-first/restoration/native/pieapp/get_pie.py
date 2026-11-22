"""Get only held-out test images and original votes from the authors' ZIP."""

import argparse
import concurrent.futures
import itertools
from pathlib import Path
from zipfile import ZipFile

import requests

URL = "https://web.ece.ucsb.edu/~ekta/projects/PieAPPv0.1/all_data_PieAPP_dataset_CVPR_2018.zip"
SIZE = 2269397487


def get_range(bounds):
    start, end = bounds
    response = requests.get(
        URL, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120
    )
    response.raise_for_status()
    assert len(response.content) == end - start, response.headers
    return response.content


def main(labels_only):
    archive = Path("pie-temporary-sparse.zip")
    tail_path = Path("pie-cent")
    tail = (
        tail_path.read_bytes()
        if tail_path.exists()
        else get_range((SIZE - 4200000, SIZE))
    )
    with archive.open("wb") as file:
        file.seek(SIZE - len(tail))
        file.write(tail)
    with ZipFile(archive) as z:
        infos = sorted(z.infolist(), key=lambda i: i.header_offset)
    ranges = []
    names = []
    for entry, next_entry in itertools.pairwise(infos):
        part = "/labels/test/" if labels_only else "/test/"
        if part in entry.filename or entry.filename.endswith("TERMS_OF_USE.pdf"):
            start = entry.header_offset
            end = next_entry.header_offset
            names.append(entry.filename)
            if ranges and start == ranges[-1][1] and end - ranges[-1][0] < 8_000_000:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))
    print(len(names), ranges, flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool, archive.open("rb+") as file:
        for (start, end), data in zip(ranges, pool.map(get_range, ranges)):
            file.seek(start)
            file.write(data)
    with ZipFile(archive) as z:
        z.extractall(members=names)
    archive.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only", action="store_true")
    main(parser.parse_args().labels_only)
