"""How reliably does the frozen score rank two real renderings of the same glyph?"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def area(row):
    return row["width"] * row["height"]


def match(rows, same_image, similar_size):
    clean = defaultdict(list)
    for row in rows:
        if not row["render_error"]:
            clean[row["char"]].append(row)
    edges = []
    for bad in rows:
        if bad["render_error"]:
            for good in clean[bad["char"]]:
                if (good["image_id"] == bad["image_id"]) != same_image:
                    continue
                distance = abs(math.log(area(good) / area(bad)))
                if similar_size and distance > math.log(1.25):
                    continue
                edges.append((distance, bad["sample_id"], good["sample_id"]))
    used = set()
    pairs = []
    by_id = {r["sample_id"]: r for r in rows}
    for _, a, b in sorted(edges):
        if a not in used and b not in used:
            used.update((a, b))
            pairs.append((by_id[a], by_id[b]))
    return {
        "count": len(pairs),
        "targets": len({b["char"] for b, _ in pairs}),
        "images": len({r["image_id"] for p in pairs for r in p}),
        "rank_correct": sum(b["ratio"] > g["ratio"] for b, g in pairs),
        "tie": sum(b["ratio"] == g["ratio"] for b, g in pairs),
        "both_individually_correct": sum(
            b["ratio"] > 1 and g["ratio"] <= 1 for b, g in pairs
        ),
    }


if __name__ == "__main__":
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    print(
        json.dumps(
            {
                "same_image": match(rows, True, False),
                "different_images": match(rows, False, False),
                "matched_area_different_images": match(rows, False, True),
            },
            indent=2,
        )
    )
