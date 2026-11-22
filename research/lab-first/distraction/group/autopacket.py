"""Blinded observer packet, with a first suggestion chosen by another vision model."""

import json
from pathlib import Path

import numpy as np

from packet import ROOT, prepare


def records():
    data = []
    with np.load(ROOT / "confirm" / "marks.npz") as arr:
        keep = dict(zip(arr["id"], arr["stratum"]))
    for root, k in [(ROOT, 6), (ROOT / "confirm", 0)]:
        opt = np.load(root / "options.npz")
        names = json.loads((root / "map.json").read_text())
        for photo, (cx, cy) in zip(opt["ids"], opt["points"][:, k]):
            if keep.get(photo) == "low":
                continue
            data.append(
                dict(
                    id=photo,
                    photo=photo,
                    cx=float(cx),
                    cy=float(cy),
                    path="ALLSTIMULI/" + names[photo] + ".jpeg",
                )
            )
    assert len(data) == len(set(r["path"] for r in data)) == 336
    np.random.default_rng(99257).shuffle(data)
    return data


if __name__ == "__main__":
    prepare("automatic", records())
    dst = Path("automatic")
    text = f"""Review the photos on the 56 six-photo sheets in {dst.resolve()}/01.jpg through 56.jpg. The small cyan ring marks a proposed removal chosen by an automated photo editor. Imagine many people looking at the ORIGINAL unmarked photo and freely painting any regions they would like a professional to erase or tone down. Some mark nothing or a single region. Give a best guess of ONE OTHER distinct region people might want edited, even if unlikely. Choose a point firmly inside it, at a distance from the first object. Keep the main subject. Use integer 0–100 percent coordinates x,y of image width and height, with y increasing downward. Give THREE probabilities in integer percentages 0–100.

p_any = fraction of ALL viewers likely to mark any separate region outside the ringed object, regardless of whether they mark the ringed point.
p_both = fraction of ALL viewers likely to mark the ringed point AND any separate region.
p_pair = fraction of ALL viewers likely to mark the ringed point AND your proposed second point in a separate region.
These are unconditional estimates and must follow p_any >= p_both >= p_pair. Keep the different meanings in mind. A contiguous section of the same object counts as one object.

Read only the whole sheets using view_image plus these instructions. No other files, image processing, outside sources, or identifying people. Save headerless 336 rows ID,x,y,p_any,p_both,p_pair to {dst.resolve()}/answers.csv. Example 1,50,36,42,18,8. Verify sequence, coordinates and probabilities. Only original unmarked-image judgments will be used to score your guesses."""
    (dst / "instructions.txt").write_text(text + "\n")
