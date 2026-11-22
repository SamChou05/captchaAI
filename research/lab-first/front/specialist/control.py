"""Prepare a household subset of manually direction-labeled Ori_COCO photographs."""

import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

WORK = Path(".work")
SOURCE = "https://huggingface.co/datasets/Viglong/OriAnyV2_Inference/resolve/dcdf1bd5b541e5406305288f7e920547eec5e681/ori_COCO.tar.gz"
CATEGORIES = {
    56: "chair",
    57: "couch",
    62: "tv",
    63: "laptop",
    68: "microwave",
    69: "oven",
    72: "refrigerator",
    74: "clock",
}


def main():
    root = WORK / "coco"
    root.mkdir(parents=True, exist_ok=True)
    archive = WORK / "coco.tgz"
    if not archive.exists():
        with urllib.request.urlopen(SOURCE, timeout=60) as f:
            archive.write_bytes(f.read())
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == "53d1ef357ef5538a0c8af94540dda220c97766e2e733b5e75b30e477fb75183d"
    )
    with tarfile.open(archive) as z:
        table = csv.DictReader(io.TextIOWrapper(z.extractfile("coco_val/coco_anno_direction_ref.csv")))
        rows = {
            f"coco_val/class_seg/white/{r['class']}/{r['uid']}.jpg": r
            for r in table
            if int(r["class"]) in CATEGORIES
        }
        identifiers = []
        for member in z:
            if member.name in rows:
                uid = rows[member.name]["uid"]
                (root / (uid + ".jpg")).write_bytes(z.extractfile(member).read())
                identifiers.append(uid)
    assert len(identifiers) == 160
    (root / "labels.json").write_text(json.dumps(list(rows.values())))
    # Group in eights solely for batching. Each frame is predicted independently.
    manifest = [
        dict(id=str(i), views=[uid + ".jpg" for uid in identifiers[i : i + 8]])
        for i in range(0, len(identifiers), 8)
    ]
    (root / "manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    main()
