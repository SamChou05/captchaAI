"""Audit overlap with published V1 Objaverse render lists using exact asset IDs."""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

WORK = Path(".work")
SOURCE = "https://huggingface.co/datasets/Viglong/Objaverse_render_random/resolve/cc2cf2cb38ca869184976392115eb0196a603877/final_ans/"
SOURCES = {
    "v1-train": (
        "obja_render_train_ex3_dataset.csv",
        "ac53441db1727207fb0574283f9a382605d2c84d74e42fc6314a3debadd44422",
    ),
    "v1-valid": (
        "obja_render_train_ex3_dataset_valid.csv",
        "a7ffc5fe24d967fb5c82b301fd4c29474b66a51bd1e731c2000ba11164a09e62",
    ),
}


def ids(path):
    with path.open() as f:
        columns = f.readline().strip().split(",")
        idx = columns.index("uid")
        col = columns.index("has_direction")
        all_ids = set()
        directional = set()
        for line in f:
            fields = line.split(",")
            uid = fields[idx].split("/")[-1]
            assert uid
            all_ids.add(uid)
            if fields[col] == "True":
                directional.add(uid)
        return all_ids, directional


def main(provenance):
    raw = Path(provenance).read_bytes()
    records = json.loads(gzip.decompress(raw) if provenance.endswith(".gz") else raw)
    uids = {k: r["uid"] for k, r in records.items()}
    results = {}
    for group, (filename, sha) in SOURCES.items():
        path = WORK / (group + ".csv")
        if not path.exists():
            subprocess.run(["curl", "-fsSL", SOURCE + filename, "-o", path], check=True)
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
        full, part = ids(path)
        results[group] = dict(
            all_ids=len(full),
            directional_ids=len(part),
            packet_included=[k for k, uid in uids.items() if uid in full],
            packet_directional=[k for k, uid in uids.items() if uid in part],
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    main(sys.argv[1])
