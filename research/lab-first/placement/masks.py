"""Read just the mask-byte columns for selected OPA rows via HTTP ranges."""

import tempfile
from concurrent.futures import ThreadPoolExecutor

from assets import path
from index import CACHE, REV, get_range, pq, prepare, requests
from mirror import encode
from sample import load


def shard(job):
    row, offset, items = job
    data = {}
    with tempfile.TemporaryFile() as tmp:
        url, parquet = prepare(tmp, row)
        got = 0
        for j in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(j)
            matches = [
                (idx - offset, f)
                for idx, f in items.items()
                if offset <= idx < offset + group.num_rows
            ]
            offset += group.num_rows
            if not matches:
                continue
            data[j] = matches
            for k in range(group.num_columns):
                col = group.column(k)
                if col.path_in_schema == "mask.bytes":
                    pos = (
                        col.dictionary_page_offset
                        if col.has_dictionary_page
                        else col.data_page_offset
                    )
                    data_bytes = get_range(
                        url, pos, pos + col.total_compressed_size - 1
                    )
                    tmp.seek(pos)
                    tmp.write(data_bytes)
                    got += len(data_bytes)
        ph = pq.ParquetFile(tmp)
        for j, matches in data.items():
            rows = ph.read_row_group(j, columns=["mask.bytes"]).to_pylist()
            for ind, file in matches:
                output = encode(rows[ind]["mask"]["bytes"])
                if file.exists():
                    assert output == file.read_bytes()
                else:
                    file.write_bytes(output)
    return got


def main():
    (CACHE / "mask").mkdir(exist_ok=True)
    listing = requests.get(
        f"https://huggingface.co/api/datasets/gokaygokay/OPA_composite/tree/{REV}/data",
        timeout=25,
    ).json()
    pending = []
    for split in ("train", "test"):
        items = {}
        for part in ["train", "singles"] if split == "train" else ["test"]:
            for pair in load(part):
                for r in pair:
                    dest = path(r, "mask")
                    if not dest.exists():
                        items[r["id"]] = dest
        offset = 0
        for row in sorted(listing, key=lambda e: e["path"]):
            if not row["path"].startswith("data/" + split + "-"):
                continue
            idx = CACHE / (row["path"].split("/")[-1] + ".csv")
            n = len(idx.read_text().splitlines()) - 1
            matching = {
                i: dest for i, dest in items.items() if offset <= i < offset + n
            }
            if matching:
                pending.append((row, offset, matching))
            offset += n
    with ThreadPoolExecutor(6) as pool:
        print("mask columns bytes", sum(pool.map(shard, pending)))


if __name__ == "__main__":
    main()
