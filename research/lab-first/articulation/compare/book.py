"""Timing and blinded pairwise judgments on MacPaw's nine book-opening comparisons."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from sources import fetch

BASE = "https://huggingface.co/datasets/macpaw-research/GenRA-human-eval/resolve/0c781eb999f24a8d0880b4926dc8f409c62171d6/"
UID = "4e1eba2d"
OPTIONS = ["A", "B", "Tie"]


def dataset():
    folder = Path("book")
    folder.mkdir(exist_ok=True)

    def rows(path):
        local = folder / Path(path).name
        fetch(BASE + path, local)
        return list(map(json.loads, local.read_text().splitlines()))

    pairs = [x for x in rows("assets/metadata.jsonl") if x["model_uid"].startswith(UID)]
    votes = rows("tables/ratings.jsonl")
    assert len(votes) == len({(v["user_id"], v["model_uid"]) for v in votes}) == 1080
    group = [v for v in votes if v["model_uid"].startswith(UID)]
    assert len(pairs) == 9 and len(group) == 27
    return folder, pairs, group


def video(folder, row, letter):
    url = row["approach_" + letter].split("@main/")[1]
    path = folder / (row["pair_id"] + letter + ".mp4")
    fetch(BASE + url, path)
    return path


def frames(path):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-an",
        "-vf",
        "scale=128:128:force_original_aspect_ratio=decrease,pad=128:128:(ow-iw)/2:(oh-ih)/2",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    pixels = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 128, 128, 3)
    delta = np.diff(pixels.astype(float), axis=0)
    motion = np.abs(delta).mean()
    extent = np.abs(pixels.astype(float) - pixels[:1]).mean(axis=(1, 2, 3)).max()
    indices = np.linspace(0, len(pixels) - 1, 8).round().astype(int)
    tiles = pixels[indices].reshape(2, 4, 128, 128, 3).transpose(0, 2, 1, 3, 4).reshape(256, 512, 3)
    return tiles, motion, extent


def infer(weights):
    from PIL import Image

    from vlm import load, score

    folder, pairs, _ = dataset()
    model, proc = load(weights)
    with open("book_scores.jsonl", "w") as fp:
        for r in pairs:
            text = (
                "Which animation is better overall for this prompt? Judge prompt adherence and motion quality, including naturalness, physical plausibility and artifacts. Ignore static appearance. Prompt: "
                + r["prompt"]
                + " Each animation has eight evenly spaced frames shown left to right in two rows of four. A is the upper two rows, B is the lower two. Answer A or B, or T for tie. Reply with one letter."
            )
            tiles, motion, extent = zip(*(frames(video(folder, r, s)) for s in "ab"))
            results = []
            for x, y in (tiles, tiles[::-1]):
                gap = np.full((12, 512, 3), 120, dtype=np.uint8)
                pic = Image.fromarray(np.concatenate((x, gap, y)))
                results.append(score(model, proc, text, ["A", "B", "T"], pic))
            print(
                json.dumps(
                    {"id": r["pair_id"], "logprobs": results, "motion": motion, "extent": extent}
                ),
                file=fp,
                flush=True,
            )


def evaluate():
    _, pairs, votes = dataset()
    scores = {
        s["id"]: s for s in map(json.loads, Path("book_scores.jsonl").read_text().splitlines())
    }
    match = {
        k: [] for k in ["other_human", "qwen", "more_motion", "larger_change", "choose_exported_A"]
    }
    for r in pairs:
        answers = np.array(
            [OPTIONS.index(x["winner"]) for x in votes if x["pair_id"] == r["pair_id"]]
        )
        assert len(answers) == 3
        match["other_human"].extend(answers == np.roll(answers, 1))
        s = scores[r["pair_id"]]
        prob = np.exp(s["logprobs"])
        prob = prob / prob.sum(axis=1, keepdims=True)
        prediction = np.argmax(prob[0] + prob[1][[1, 0, 2]])
        match["qwen"].extend(answers == prediction)
        match["more_motion"].extend(answers == np.argmax(s["motion"]))
        match["larger_change"].extend(answers == np.argmax(s["extent"]))
        match["choose_exported_A"].extend(answers == 0)
    seconds = np.array([x["response_time_ms"] / 1000 for x in votes])
    return {
        "pairs": len(pairs),
        "n_votes": len(votes),
        "seconds_min_q1_median_q3_max": np.quantile(seconds, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "matching_of_27": {k: int(np.sum(x)) for k, x in match.items()},
        "votes": {k: sum(v["winner"] == k for v in votes) for k in OPTIONS},
    }


if __name__ == "__main__":
    if sys.argv[1:]:
        infer(sys.argv[1])
    else:
        print(json.dumps(evaluate(), indent=2))
