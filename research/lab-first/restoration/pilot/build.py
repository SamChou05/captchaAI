"""Assemble the offline photo pilot from the verified RefSR-18K cache."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = Path.home() / ".cache/captcha-research/restoration-pilot"
FREE = [50, 45, 24, 114, 59, 170, 9, 76, 197]
OOD_INDEX_SHA = "deda29c7dbd569cc576e18a2a2ef69aa3360b473af29c73bd613184a7ead78fe"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import inputs


def build():
    refs = inputs.ROOT / "refs"
    # Require the prepared cache so inputs.load() never needs to fetch missing CSVs.
    for name in inputs.HASHES:
        if not (refs / name).is_file():
            raise FileNotFoundError(refs / name)
    data = inputs.load()
    paths = json.loads((refs / "paths.json").read_text())
    index = "".join(
        f"{k} {paths[k][0]}\n"
        for k in sorted(paths)
        if k.startswith("test_out_domain_images/")
    )
    if hashlib.sha256(index.encode()).hexdigest() != OOD_INDEX_SHA:
        raise ValueError("Unexpected out-of-domain image index")

    # Reuse the same shortlist and stable margin ordering as the parent experiment.
    pair_index = data["best"].argmax(axis=1)
    left, right = inputs.A[pair_index], inputs.B[pair_index]
    groups = np.arange(len(pair_index))
    gap = np.abs(data["score"][groups, left] - data["score"][groups, right])
    close = (np.argsort(gap, kind="stable")[:50] + 1).tolist()
    controls = [
        int(i) + 1
        for i in np.argsort(-gap, kind="stable")
        if not data["pristine"][i] and i + 1 not in FREE
    ][:16]
    selected = FREE + close + controls
    if len(set(selected)) != len(selected):
        raise ValueError("Free, close and control groups must be disjoint")
    images = OUTPUT / "images"
    images.mkdir(parents=True, exist_ok=True)
    catalog = {
        "free": FREE,
        "close": close,
        "controls": controls,
        "pairs": {},
        "feedback": {},
    }
    key = {"dataset": inputs.REV, "specialist": inputs.MODEL, "items": {}}
    hashes = set()
    for group in selected:
        i = group - 1
        pair = ["ABCD"[left[i]], "ABCD"[right[i]]]
        catalog["pairs"][group] = pair
        judgments = {
            "scores": data["score"][i].tolist(),
            "ranks": data["ranks"][i].tolist(),
        }
        if group in FREE:
            catalog["feedback"][group] = judgments
        else:
            key["items"][group] = {
                **judgments,
                "stratum": "close" if group in close else "control",
                "finalists": pair,
                "includes_pristine": bool(data["pristine"][i]),
            }
        for slot in ["LR", *(pair if group in FREE else "ABCD")]:
            filename = "LR" if slot == "LR" else "HR_" + slot
            sha = paths[f"test_out_domain_images/{group:04}/{filename}.png"][0]
            source = inputs.ROOT / "images" / (sha + ".png")
            blob = source.read_bytes()
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError(f"Image checksum mismatch for {source}")
            if sha in hashes:
                raise ValueError(f"Repeated image in the pilot at {group}/{slot}")
            hashes.add(sha)
            (images / f"{group}-{slot}.png").write_bytes(blob)

    (OUTPUT / "catalog.js").write_text("const catalog = " + json.dumps(catalog) + ";\n")
    (OUTPUT / "key.json").write_text(json.dumps(key) + "\n")
    for name in ("style.css", "app.js", "index.html"):
        shutil.copyfile(HERE / name, OUTPUT / name)
    # A Finder entry point that opens consent before showing a free-play image.
    (OUTPUT / "study.html").write_text(
        '<!doctype html><html lang="en"><title>Restoration study</title>'
        '<meta http-equiv="refresh" content="0;url=index.html?study=1">'
        '<a href="index.html?study=1">Open study</a></html>\n'
    )
    print(
        f"{len(FREE)} free, {len(close)} close, {len(controls)} controls, {len(hashes)} PNGs"
    )
    print(OUTPUT / "index.html")


if __name__ == "__main__":
    build()
