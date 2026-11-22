"""Blinded head-to-head design decision using two candidates on each screen."""

import csv
import json
import sys

import numpy as np

from evaluate import ROOT, Clusters, hash_id, load, predict, take, triage_rows, weight
from train import key, read

FOLDER = ROOT / "pairs"


def cases():
    d = load()
    cal = d["split"] == "eval"
    test = d["split"] == "test"
    p = predict(d, ["c", "hierarchy", "dino"], cal)
    w = weight(d, p, cal, "human")
    rows = triage_rows(take(d, test), p[test], w, "human", "clickable")
    rows.sort(key=lambda r: hash_id("display|" + r["screen"]))
    for r in rows:
        r["blue_leader"] = hash_id("blue|" + r["screen"]) % 2 == 0
    return rows


def render():
    from PIL import Image, ImageDraw

    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "instructions.txt").write_text(
        """Each panel is a phone screen with two outlined elements, blue and pink. Which of the two elements would be LESS likely to look tappable to a person seeing that screen? Judge the original contents. B means the blue-outlined element looks less tappable. P means the pink-outlined element looks less tappable. Give your first and best choice, resolving ties if needed. Each sheet holds 4 panels left to right, except the last sheet with one panel. Save one row per sheet in a headerless CSV, with the sheet number followed by one letter per panel, e.g. 1,B,P,P,B. There are 74 sheets, numbered 01 to 74, and 293 panels. No explanations.\n"""
    )
    info = {key(r): r for r in read(ROOT / "data/manifest.jsonl")}
    rows = cases()
    for j, r in enumerate(rows):
        if j % 4 == 0:
            sheet = Image.new("RGB", (min(4, len(rows) - j) * 300, 512), "#dddddd")
        a = info[r["leader"]]
        b = info[r["runner_up"]]
        assert a["img_id"] == b["img_id"]
        with Image.open(a["image_path"]) as im:
            p = im.convert("RGB").resize((288, 512), Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(p)
        for z, color in zip(
            (a, b) if r["blue_leader"] else (b, a), ("#149cfe", "#ff13bc"), strict=True
        ):
            box = tuple(round(x / 5) for x in z["bounds"])
            pen.rectangle(box, outline=color, width=2)
        sheet.paste(p, (j % 4 * 300 + 6, 0))
        if j % 4 == 3 or j == len(rows) - 1:
            sheet.save(
                FOLDER / f"sheet_{1 + j // 4:02d}.jpg", quality=94, subsampling=0
            )


def score():
    rows = cases()
    with (FOLDER / "answers.csv").open() as f:
        decisions = list(csv.reader(f))
    assert [int(r[0]) for r in decisions] == list(range(1, 75))
    votes = [v for s, *xs in decisions for v in xs]
    assert set(votes) == {"B", "P"}
    change = np.array(
        [(vote == "B") != r["blue_leader"] for vote, r in zip(votes, rows, strict=True)]
    )
    leader = np.array([r["baseline"] for r in rows])
    runner = np.array([1 - r["n_runner"] / 5 for r in rows])
    codex = np.where(change, runner, leader)
    assisted = np.array([r["assisted"] for r in rows])
    c = Clusters([r["app"] for r in rows])
    return {
        "n": len(rows),
        "apps": c.n,
        "selected_other": int(change.sum()),
        "baseline": leader.mean(),
        "vote": assisted.mean(),
        "codex": codex.mean(),
        "codex minus base": c.interval(codex - leader),
        "vote minus codex": c.interval(assisted - codex),
    }


if __name__ == "__main__":
    if "--render" in sys.argv:
        render()
    else:
        r = score()
        f = ROOT / "pairwise.json"
        if "--check" in sys.argv:
            assert r == json.loads(f.read_text())
        else:
            f.write_text(json.dumps(r, indent=2) + "\n")
        print(r)
