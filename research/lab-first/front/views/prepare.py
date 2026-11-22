"""Group the three original cameras into trials with two successful raters."""

import json
from collections import defaultdict
from pathlib import Path

from fetch import FOLDERS

ATTRIBUTES = [
    "projected_area",
    "silhouette_length",
    "above",
    "surface_visibility",
    "viewpoint_entropy",
    "viewpoint_kullback_leibler",
    "mutual_information",
    "max_depth",
]


def trials(split):
    menus = defaultdict(list)
    for f in sorted(Path("meta").glob(split + "-*")):
        for row in map(json.loads, f.read_text().splitlines()):
            menus[row["model_id"], row["camera_idx"] // 3].append(row)
    for (mesh, group), r in sorted(menus.items()):
        r.sort(key=lambda x: x["camera_idx"])
        assert len(r) == 3
        assert all(x["annotation_failed"] == r[0]["annotation_failed"] for x in r)
        valid = [i for i, bad in enumerate(r[0]["annotation_failed"]) if not bad]
        if len(valid) != 2:
            continue
        rankings = []
        times = []
        for i in valid:
            labels = [x["annotation_labels"][i] for x in r]
            ranks = [labels.index(w) for w in ["best", "second", "worst"]]
            rankings.append(ranks)
            times.append([r[c]["annotation_duration"][i] for c in ranks])
        yield {
            "split": split,
            "mesh": mesh,
            "category": r[0]["category"],
            "key": f"{mesh}:{group}",
            "cameras": [x["camera_idx"] for x in r],
            "rankings": rankings,
            "durations": times,
            "geometry": [[x[col] for col in ATTRIBUTES] + x["cartesian_coords"] for x in r],
        }


def run():
    for name, splits in [("sample", ["test", "valid"]), ("train", ["train"])]:
        rows = [r for split in splits for r in trials(split)]
        for folder, categories in FOLDERS.items():
            subset = [r for r in rows if r["category"] in categories]
            if subset:
                folder.mkdir(exist_ok=True)
                (folder / (name + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in subset)
                )


if __name__ == "__main__":
    run()
