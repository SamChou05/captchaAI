"""Repeat the original four-output ranking on the 50 closest specialist decisions."""

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import evaluate, interval
from inputs import HERE, ROOT, A, B, cols, load, rows
from observers import predictions

FOLDER = ROOT / "blind/four"
URL = "https://arxiv.org/html/2603.24198v1"


def order():
    score = np.sort(cols(rows("model.csv"), "score"), axis=1)
    low = np.argsort(score[:, -1] - score[:, -2], kind="stable")[:50]
    return np.random.default_rng(12890).permutation(low)


def packet(ids):
    from packet import write_panel

    path = ROOT / "refs/paper.html"
    if path.exists():
        webpage = path.read_text()
    else:
        with urlopen(URL, timeout=30) as response:
            webpage = response.read().decode()
    quote = webpage.split('<blockquote id="Pt0.A1.SS1.p3.1"', 1)[1]
    quote = quote.split(">", 1)[1].split("</blockquote>", 1)[0]
    rubric = html.unescape(re.sub("<[^>]+>", "", quote))
    instructions = """Rank the four restorations by the original annotator instructions reproduced below. LR reference is centered in the left column. On the right are four candidates, A upper left, B upper right, C lower left, D lower right. Use one rank for each, 1 best to 4 worst.

Inspect all 50 panels in order, 001.png through 050.png, via view_image. Work entirely within this directory and use only these panels and these instructions. Save progressively to answers.csv as headerless rows, filename, rank of A, rank of B, rank of C, rank of D, e.g. 001.png,2,4,1,3. No outside information, agents, image processing, code for decisions or other files. Verify format and count and report what study context was visible. Original annotation guidelines follow.

"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "instructions.md").write_text(instructions + rubric)
    meta = json.loads((ROOT / "refs/paths.json").read_text())
    positions = [(0, 256), (512, 0), (1024, 0), (512, 512), (1024, 512)]
    for number, group in enumerate(ids + 1, 1):
        names = ["LR", "HR_A", "HR_B", "HR_C", "HR_D"]
        write_panel(FOLDER / f"{number:03}.png", meta, group, names, positions)


def freeze(ids):
    with (FOLDER / "answers.csv").open() as f:
        records = list(csv.reader(f))
    assert [r[0] for r in records] == [f"{k:03}.png" for k in range(1, 51)]
    assert all(len(r) == 5 and set(r[1:]) <= set("1234") for r in records)
    with (HERE / "four_ranks.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "panel", "rank_A", "rank_B", "rank_C", "rank_D"])
        for g, r in zip(ids + 1, records):
            w.writerow([g, *r])


def score(ids):
    with (HERE / "four_ranks.csv").open() as f:
        rec = list(csv.DictReader(f))
    assert np.array_equal(ids + 1, [int(r["group"]) for r in rec])
    ranks = np.array([[int(r["rank_" + s]) for s in "ABCD"] for r in rec])
    d = load()
    human = d["votes"][ids]
    others = (human.sum(2, keepdims=True) - human) / 2
    model = ranks[:, B] - ranks[:, A]
    margin = d["feat"][ids, :, 0]
    top = d["best"][ids]
    codex2 = predictions(d)[ids]
    data = {}
    for name, select in [("top2", top), ("all_pairs", np.ones_like(top))]:
        cases = others[select]
        scores = {
            "human": human[select],
            "codex4": np.sign(model[select, None]),
            "specialist": np.sign(margin[select, None]),
        }
        if name == "top2":
            scores["codex2"] = codex2[:, None]
        means = {
            k: (0.5 + 0.5 * v * cases).reshape(50, -1).mean(1)
            for k, v in scores.items()
        }
        result = {k: interval(100 * v) for k, v in means.items()}
        result["human_minus_codex4_pp"] = interval(
            100 * (means["human"] - means["codex4"])
        )
        if name == "top2":
            result["codex4_minus_codex2_pp"] = interval(
                100 * (means["codex4"] - means["codex2"])
            )
        data[name] = result

    # Matched source folds restricted to these 50 groups. The new Codex
    # rank difference encodes both direction and separation (up to 3).
    f = d["fold"][ids]
    votes = human[top]
    target = 0.5 + 0.5 * others[top]
    signals = np.stack([margin[top], codex2, model[top]], axis=-1)
    base = np.broadcast_to(signals[:, None, :], (50, 3, 3))
    feats = np.concatenate([base, votes[:, :, None]], axis=-1)
    configs = {
        "specialist_codex2": [0, 1],
        "specialist_codex4": [0, 2],
        "all_automatic": [0, 1, 2],
        "specialist_human": [0, 3],
        "all_automatic_human": [0, 1, 2, 3],
    }
    data["matched_fits"] = {
        k: evaluate(f, feats[:, :, cols], target).mean(0).tolist()
        for k, cols in configs.items()
    }
    (ROOT / "four_way.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_mutually_exclusive_group()
    cmd.add_argument("--packet", action="store_true")
    cmd.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    ids = order()
    if args.packet:
        packet(ids)
    else:
        if args.freeze:
            freeze(ids)
        score(ids)
