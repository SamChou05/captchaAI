"""Identify unmatched same-class boxes and extract independent classification votes."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

VOTES = Path("study/our_datasets/unbiased_samples")


def norm(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def author_rows():
    for file in sorted(VOTES.glob("COCO_*.json")):
        data = json.loads(file.read_text())
        for name, items in data["objects"].items():
            for r in items:
                yield name, file.stem.split("_")[1], r


def coco(file):
    j = json.loads(Path(file).read_text())
    classes = {r["id"]: norm(r["name"]) for r in j["categories"]}
    index = defaultdict(list)
    for r in j["annotations"]:
        x, y, w, h = r["bbox"]
        index[f"{r['image_id']:012d}.jpg"].append(
            (classes[r["category_id"]], [x, y, x + w, y + h], bool(r.get("iscrowd")))
        )
    return index


def overlap(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    x = (a[2] - a[0]) * (a[3] - a[1])
    y = (b[2] - b[0]) * (b[3] - b[1])
    return area / max(x + y - area, 1e-9), area / max(x, 1e-9)


def candidates():
    old = coco("orig-instances.json")
    improved = coco("instances_valrem.json")
    people = {k for _, _, r in author_rows() for x in r["unbiased_annotation_info"] for k in x}
    for name, group, r in author_rows():
        label = norm(r["proposed_class"])
        box = r["bbox"]
        assert box[0] <= box[2] and box[1] <= box[3]
        existing = [b for cls, b, _ in old[name] if cls == label]
        any_iou = max((overlap(box, b)[0] for _, b, _ in old[name]), default=0)
        cover = max((overlap(box, b)[1] for b in existing), default=0)
        if not existing or any_iou >= 0.1 or cover >= 0.5:
            continue
        rem = max(
            (overlap(box, b)[0] for cls, b, crowd in improved[name] if cls == label and not crowd),
            default=0,
        )
        # All proposal-prompted donors are outside the entire unprompted panel.
        donors = [v[0] for k, v in r["annotation_info"].items() if k not in people]
        if not donors:
            continue
        panel = {}
        for record in r["unbiased_annotation_info"]:
            for k, v in record.items():
                panel.setdefault(k, v)
        yield {
            "id": r["mo_id"],
            "image": name,
            "class": label,
            "group": group,
            "bbox": box,
            "existing": len(existing),
            "old_iou": any_iou,
            "cover": cover,
            "rem_iou": rem,
            "flag": [int(norm(v["vote"]) == label) for v in donors],
            "seconds": [v["time"] for v in donors],
            "panel": [int(norm(x["vote"]) == label) for x in panel.values()],
            "panel_abstentions": sum(v["vote"] == "cantsolve" for v in panel.values()),
            "panel_ids": list(panel),
            "also_prompted": [k in r["annotation_info"] for k in panel],
            "unsuggested_seconds": [x["time"] for x in panel.values()],
        }


def run():
    ordered = sorted(candidates(), key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    chosen = {}
    for r in ordered:
        chosen.setdefault(r["image"], r)
    print("Eligible boxes", len(ordered), "unique images", len(chosen))
    Path("sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chosen.values()))


if __name__ == "__main__":
    run()
