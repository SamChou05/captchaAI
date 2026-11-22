"""Audit HanDyVQA menus and score the five single-answer demos from the project page."""

import collections
import json
import re
import statistics
import sys
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
import requests
from mlx_vlm import load
from PIL import Image

from qwen import score

REV = "30d7f45cbcd14cfbd28862e50e865a5b8f878d98"
URL = f"https://huggingface.co/datasets/aist-cvrt/HanDyVQA/resolve/{REV}/"
ASSETS = "https://masatate.github.io/HanDyVQA-project-page/assets/"
CLIPS = [
    "action_0015-BYc2FZib",
    "location_0097-D4ES4VkS",
    "parts_0019-0ajwOo8u",
    "process_0072-DiDiO4OC",
    "state_0108-DhPicguA",
]


def obtain(url, name):
    path = Path(name)
    if not path.exists():
        response = requests.get(url + name, timeout=45)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def load_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while len(frames) < round(5 * fps):
        ok, img = cap.read()
        if not ok:
            break
        # The demo appends the answers below the 200px-high video and
        # adds mask illustrations after 5 s. Keep only the source viewport.
        assert img.shape[:2] == (480, 864)
        half = 178 if path.name.startswith(("parts_", "state_")) else 134
        viewport = img[:200, 432 - half : 432 + half]
        image = Image.fromarray(cv2.cvtColor(viewport, cv2.COLOR_BGR2RGB))
        image.thumbnail((384, 256))
        frames.append(image)
    cap.release()
    indices = np.rint(np.linspace(0, len(frames) - 1, 16)).astype(int)
    return [frames[i] for i in indices], len(frames) / fps


def audit(rows):
    sides = re.compile(r"\b(?:left|right)\b")
    counts = collections.Counter()
    words = collections.defaultdict(list)
    for r in rows:
        cat = r["question_type"]
        options = [o.lower() for o in r["options"]]
        words[cat].append(sum(len(o.split()) for o in options))
        if len(r["answer_idx"]) == 1:
            gold = options[r["answer_idx"][0]]
            swapped = sides.sub(lambda m: "left" if m[0] == "right" else "right", gold)
            if len(sides.findall(gold)) == 1 and swapped in options:
                counts[cat] += 1
    return {
        "single_side_contrast": dict(counts),
        "median_menu_words": {c: statistics.median(n) for c, n in words.items()},
    }


def controls(train, test):
    times = collections.defaultdict(list)
    for row in train:
        times[row["video_id"]].append(row["time"])
    delta = [
        min(
            (abs(t - row["time"]) for t in times.get(row["video_id"], [])),
            default=float("inf"),
        )
        for row in test
    ]
    accuracy = collections.defaultdict(list)
    for row in test:
        if row["question_type"] == "objects":
            continue
        tokens = [set(re.findall(r"\w+", s.lower())) for s in row["options"]]
        score = np.array(
            [[len(a & b) / max(1, len(a | b)) for b in tokens] for a in tokens]
        ).mean(1)
        top = np.isclose(score, score.max())
        accuracy[row["question_type"]].append(top[row["answer_idx"][0]] / top.sum())
    return {
        "shared_source_ids": len(set(times) & {r["video_id"] for r in test}),
        "seen_source_questions": int(np.isfinite(delta).sum()),
        "overlapping_intervals": sum(t < 5 for t in delta),
        "central_accuracy": {k: float(np.mean(x)) for k, x in accuracy.items()},
    }


def run(model_path):
    splits = {}
    for split in ["train", "validation", "test"]:
        source = obtain(URL, split + ".jsonl")
        splits[split] = list(map(json.loads, source.read_text().splitlines()))
    rows = {r["question_id"]: r for items in splits.values() for r in items}
    report = {
        "sizes": {k: len(rs) for k, rs in splits.items()},
        "test": audit(splits["test"]),
        "examples": {},
    }
    report["controls"] = controls(splits["train"], splits["test"])
    model, proc = load(model_path)
    ids = mx.array(
        [proc.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(5)]
    )
    # Demo filenames use the previous IDs. Matched by printed question,
    # choices and answer to the public v2 menus.
    ids_v2 = [
        "action_0015",
        "location_0086",
        "parts_0017",
        "process_0070",
        "state_0100",
    ]
    for name, key in zip(CLIPS, ids_v2, strict=True):
        row = rows[key]
        frames, duration = load_frames(obtain(ASSETS, name + ".mp4"))
        question = (
            row["question"]
            + "\n"
            + "\n".join(f"{i}. {opt}" for i, opt in enumerate(row["options"]))
            + "\nReply with the digit of the best option only."
        )
        result = {"seconds": duration, "key": row["answer_idx"][0]}
        for mode, images in [
            ("sequence", frames),
            ("middle", [frames[8]]),
            ("center_excerpt", frames[4:12]),
        ]:
            result[mode] = score(model, proc, question, images, ids)["probs"]
        report["examples"][key] = result
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(sys.argv[1])
