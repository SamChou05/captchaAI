"""Join public Taperception IDs to original Rico hierarchies and screenshots."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
FIELDS = (
    "class",
    "text",
    "resource-id",
    "clickable",
    "long-clickable",
    "focusable",
    "enabled",
    "selected",
    "visible-to-user",
    "visibility",
    "scrollable-horizontal",
    "scrollable-vertical",
    "checked",
    "checkable",
)


def walk(node, parents=()):
    yield node, parents
    for child in node.get("children", []):
        yield from walk(child, parents + (node,))


def atomic_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(path)


def main():
    with (ROOT / "ui_details.csv").open() as f:
        app = {r["UI Number"]: r["App Package Name"] for r in csv.DictReader(f)}
    by_screen = defaultdict(list)
    with (ROOT / "tap.csv").open() as f:
        for idx, row in enumerate(csv.DictReader(f)):
            by_screen[row["img_id"]].append((idx, row))

    joined = {}
    for sid, items in by_screen.items():
        image = ROOT / "screens" / f"{sid}.jpg"
        hierarchy = image.with_suffix(".json")
        with Image.open(image) as im:
            width, height = im.size
        data = json.loads(hierarchy.read_bytes())
        root = data["activity"]["root"]
        by_pointer = defaultdict(list)
        for node, parents in walk(root):
            by_pointer[node.get("pointer")].append((node, parents))
        for idx, item in items:
            matches = by_pointer[item["object_id"]]
            # One hierarchy includes a repeated identical leaf under the same parent.
            if not matches or any(m != matches[0] for m in matches[1:]):
                raise ValueError(f"Missing or ambiguous node {sid}/{item['object_id']}")
            node, parents = matches[0]
            parent = parents[-1] if parents else {}
            bounds = node["bounds"]
            frame_width, frame_height = 1440, 2560
            left, top, right, bottom = bounds
            desc = node.get("content-desc", [])
            if isinstance(desc, list):
                desc = " ".join(str(t) for t in desc if t)
            within_frame = (
                0 <= left < right <= frame_width and 0 <= top < bottom <= frame_height
            )
            intersects_frame = max(left, 0) < min(right, frame_width) and max(
                top, 0
            ) < min(bottom, frame_height)
            properties = {k.replace("-", "_"): node.get(k) for k in FIELDS}
            joined[idx] = {
                **item,
                "label": int(item["label"]),
                "raters_marked_tappable": int(item["raters_marked_tappable"]),
                "app": app[sid],
                "activity_package": data["activity_name"].split("/")[0],
                "image_path": str(image),
                "image_width": width,
                "image_height": height,
                "frame_width": frame_width,
                "frame_height": frame_height,
                "bounds": bounds,
                "root_bounds": root["bounds"],
                "pointer_occurrences": len(matches),
                "within_frame": within_frame,
                "intersects_frame": intersects_frame,
                **properties,
                "content_desc": desc,
                "parent_class": parent.get("class"),
                "parent_clickable": parent.get("clickable"),
                "ancestor_clickable": any(p.get("clickable") for p in parents),
                "ancestor_scrollable": any(
                    p.get("scrollable-vertical") or p.get("scrollable-horizontal")
                    for p in parents
                ),
                "descendant_clickable": any(
                    n.get("clickable") for n, path in walk(node) if path
                ),
                "depth": len(parents),
                "child_count": len(node.get("children", [])),
                "sibling_count": max(len(parent.get("children", [])) - 1, 0),
            }
    atomic_jsonl(ROOT / "manifest.jsonl", [joined[k] for k in sorted(joined)])
    print(len(joined), "joined")


if __name__ == "__main__":
    main()
