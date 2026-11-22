"""Check annotation coverage, source independence and clickability metadata."""

import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def counts(rows):
    # Values in each array index the number of positive votes, 0 to 5.
    votes = Counter((r["clickable"], r["raters_marked_tappable"]) for r in rows)
    return {
        "elements": len(rows),
        "screens": len({r["img_id"] for r in rows}),
        "source_apps": len({r["app"] for r in rows}),
        "activity_packages": len({r["activity_package"] for r in rows}),
        "activity_differs_from_app": sum(
            r["app"] != r["activity_package"] for r in rows
        ),
        "clickable_votes_0_to_5": [votes[True, n] for n in range(6)],
        "unclickable_votes_0_to_5": [votes[False, n] for n in range(6)],
        "disabled": sum(not r["enabled"] for r in rows),
        "clickable_disabled": sum(r["clickable"] and not r["enabled"] for r in rows),
        "unclickable_has_clickable_ancestor": sum(
            not r["clickable"] and r["ancestor_clickable"] for r in rows
        ),
        "unclickable_has_clickable_descendant": sum(
            not r["clickable"] and r["descendant_clickable"] for r in rows
        ),
        "leaf_nodes": sum(r["child_count"] == 0 for r in rows),
        "clickable_majority_negative": sum(votes[True, n] for n in range(3)),
        "unclickable_majority_positive": sum(votes[False, n] for n in range(3, 6)),
    }


def main():
    with (ROOT / "manifest.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    with (ROOT / "tap.csv").open() as f:
        original = list(csv.DictReader(f))
    assert (
        len(rows)
        == len(original)
        == len({(r["img_id"], r["object_id"]) for r in rows})
        == 18667
    )
    for r, source in zip(rows, original):
        assert all(str(r[k]) == value for k, value in source.items())
        assert r["label"] == int(r["raters_marked_tappable"] < 3)
        assert type(r["clickable"]) is bool
        assert (
            r["within_frame"] and r["visible_to_user"] and r["visibility"] == "visible"
        )
        assert r["frame_width"] == 1440 and r["frame_height"] == 2560
        assert r["image_width"] * 2560 == r["image_height"] * 1440

    screens = {r["img_id"]: r for r in rows}
    assert len(screens) == 3218
    image_sizes = Counter()
    hashes = {}
    for sid, r in screens.items():
        image = Path(r["image_path"])
        with Image.open(image) as im:
            im.load()
            assert im.size == (r["image_width"], r["image_height"])
            image_sizes[f"{im.width}x{im.height}"] += 1
        hashes[sid] = hashlib.sha256(image.read_bytes()).hexdigest()

    splits = {
        s: [r for r in rows if r["split"] == s] for s in ("train", "eval", "test")
    }
    for s, t in combinations(splits, 2):
        for key in ("app", "img_id"):
            assert {r[key] for r in splits[s]}.isdisjoint({r[key] for r in splits[t]})
    seen_rows = splits["train"] + splits["eval"]
    seen_packages = {r["activity_package"] for r in seen_rows}
    seen_hashes = {hashes[r["img_id"]] for r in seen_rows}
    repeats = Counter(
        r["activity_package"]
        for r in splits["test"]
        if r["activity_package"] in seen_packages
    )
    result = {
        "all": counts(rows),
        "splits": {s: counts(items) for s, items in splits.items()},
        "test_enabled_unseen_activity_without_clickable_descendants": counts(
            [
                r
                for r in splits["test"]
                if r["enabled"]
                and r["activity_package"] not in seen_packages
                and not r["descendant_clickable"]
            ]
        ),
        "pairwise_overlap_source_apps_and_screens": 0,
        "test_elements_in_previously_seen_activity_packages": repeats,
        "test_elements_on_identical_source_jpeg_seen_train_or_eval": sum(
            hashes[r["img_id"]] in seen_hashes for r in splits["test"]
        ),
        "screen_resolutions": image_sizes,
        "repeated_identical_pointer": [
            [r["img_id"], r["object_id"]] for r in rows if r["pointer_occurrences"] > 1
        ],
    }
    (ROOT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
