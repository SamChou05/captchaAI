"""Join the licensed clip IDs across public tables, retaining ordinary social scenes."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

BG = Path("bgs-finetuning-fed53d7d9984deed922ca48f013eb59fa2ed8c35")
SJ = "https://raw.githubusercontent.com/garciakathy/similarity-judgments-data-driven/af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2"
BAD = {
    "hunting",
    "wrestling",
    "kicking",
    "smoking",
    "bathing",
    "spitting",
    "pushing",
    "throwing",
    "crying",
    "drilling",
}
WORDS = re.compile(
    r"\b(?:weapon\w*|gun\w*|rifle\w*|knife|knives|cutting|sword\w*|slap\w*|hit(?:s|ting)?|fight\w*|punch\w*|kick\w*|attack\w*|wrestl\w*|war|blood\w*|injur\w*|sick\w*|hospital\w*|medic\w*|surg\w*|doctor\w*|patient\w*|dental|dentist\w*|hunt\w*|dead|naked|shoot\w*|shot\w*|intimat\w*|kiss\w*|police|arrest\w*|bathtub|nude|nursing|clinic\w*|beating|danger\w*|sex\w*|firearm\w*|boxer\w*|boxing|combat\w*)\b",
    re.IGNORECASE,
)


def csvrows(src):
    with Path(src).open() as f:
        return list(csv.DictReader(f))


def main():
    base = BG / "data/raw/utils"
    allitems = csvrows(base / "video_mapping.csv")
    categories = {}
    for split in ["train", "test"]:
        for r in csvrows("sj_" + split + "_categories.csv"):
            categories[r["video_name"]] = (split, r["action_categories"])
    captions = defaultdict(list)
    for r in csvrows(base / "captions.csv"):
        captions[r["video_name"]].append(r["caption"])
    normative = defaultdict(lambda: defaultdict(list))
    for r in csvrows("individual_subject_ratings.csv"):
        k = r["question_name"]
        if k in ["joint", "cooperation", "communicating"]:
            normative[r["video_name"]][k].append(float(r["likert_response"]))
    rows = []
    for r in allitems:
        i = int(r["index"])
        v = r["video_name"]
        split, cat = categories[v]
        assert captions[v] and len(normative[v]) == 3, (v, len(captions[v]))
        if cat in BAD or WORDS.search(" ".join(captions[v])):
            continue
        rows.append(
            {
                "id": i,
                "name": v,
                "split": split,
                "category": cat,
                "captions": captions[v],
                "ratings": normative[v],
            }
        )
    Path("items.json").write_text(json.dumps(rows))
    names = {r["id"]: r for r in rows}
    probes = {}
    for tag, path, split in [
        ("train", BG / "data/interim/similarity/all_triplets.csv", "train"),
        ("old_test", BG / "data/interim/similarity/all_triplets.csv", "test"),
        ("new_test", Path("sj_test_triplets.csv"), "test"),
    ]:
        selected = []
        participants = {}
        for rec in csvrows(path):
            ids = [int(rec[f"stim{n}_name"]) for n in (1, 2, 3)]
            if not all(k in names and names[k]["split"] == split for k in ids):
                continue
            k = rec["participation"]
            if k not in participants:
                participants[k] = len(participants)
            chosen = int(rec["choice"])
            assert chosen in ids
            if len(set(ids)) != 3:
                continue
            ids = sorted(ids)
            selected.append(
                ids + [ids.index(chosen), participants[k], float(rec["response_time"])]
            )
        probes[tag] = np.asarray(selected)
        print(
            tag,
            len({s["id"] for s in rows if s["split"] == split}),
            len(selected),
            len(participants),
            flush=True,
        )
    np.savez_compressed("trials.npz", **probes)
    Path("images").mkdir(exist_ok=True)
    tree = {
        r["path"]: r["sha"] for r in json.loads(Path("sj.tree").read_text())["tree"]
    }

    def image(row):
        name = "data/raw/images/" + Path(row["name"]).stem + ".png"
        dst = Path("images", str(row["id"]) + ".png")
        if dst.exists():
            im = dst.read_bytes()
        else:
            req = requests.get(SJ + "/" + quote(name), timeout=45)
            req.raise_for_status()
            im = req.content
        assert (
            hashlib.sha1(b"blob " + str(len(im)).encode() + b"\0" + im).hexdigest()
            == tree[name]
        )
        if not dst.exists():
            dst.write_bytes(im)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(image, rows))


if __name__ == "__main__":
    main()
