"""Score contact timing using all ten images with local Qwen3.5-9B."""

import csv
import json
import sys
from pathlib import Path

import cv2
import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

from download import read_frames


def prompt(action, task):
    event = (
        "contact begins (two things first touch or start moving together)"
        if action == "contact"
        else "contact ends (two things separate or stop moving together)"
    )
    question = (
        "You are shown ten consecutive frames, in time order, of a hand manipulating an object. "
        f"Locate the moment when {event}. "
    )
    if task == "binary":
        return question + (
            "Does this happen in the first five frames (0) or the last five frames (1)? "
            "Reply with just 0 or 1."
        )
    return question + (
        "Number the frames 0 to 9 in the displayed order. "
        "Which frame first shows this event? Reply with one digit only."
    )


def score(model, proc, question, imgs, ids):
    q = apply_chat_template(
        proc,
        model.config,
        question,
        num_images=len(imgs),
        enable_thinking=False,
    )
    obs = None
    for part in stream_generate(
        model, proc, q, image=imgs, max_tokens=1, enable_thinking=False
    ):
        if part.logprobs is None:
            continue
        lp = part.logprobs.reshape(-1)[ids].astype(mx.float32)
        obs = {
            "probs": mx.softmax(lp).tolist(),
            "digit_mass": mx.exp(lp).sum().item(),
            "tokens": part.prompt_tokens,
        }
    assert obs and obs["tokens"] >= 15 * len(imgs)
    return obs


def main(model_path, task):
    dest = Path(f"{task}.jsonl")
    done = (
        {json.loads(line)["key"] for line in dest.read_text().splitlines()}
        if dest.exists()
        else set()
    )
    mx.set_cache_limit(256 * 1024**2)
    model, proc = load(model_path)
    tokens = [
        proc.tokenizer.encode(str(i), add_special_tokens=False)
        for i in range(10 if task == "exact" else 2)
    ]
    assert all(len(t) == 1 for t in tokens)
    ids = mx.array([t[0] for t in tokens])
    with open("manifest.csv") as source, dest.open("a") as output:
        for row in csv.DictReader(source):
            if row["key"] in done:
                continue
            frames = read_frames(row["video"])
            start = int(row["start"])
            images = [
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for frame in frames[start : start + 10]
            ]
            assert len(images) == 10
            for im in images:
                im.thumbnail((256, 192))
            if task == "state":
                queries = [[im] for im in images]
                question = (
                    "Is the hand visibly touching or holding a physical object? "
                    "If there is contact answer 1. If the hand is absent or separate answer 0. "
                    "Reply with just 0 or 1."
                )
            else:
                queries = [images]
                question = prompt(row["action"], task)
            scores = []
            for imgs in queries:
                obs = score(model, proc, question, imgs, ids)
                scores.append(obs)
            result = {"key": row["key"]}
            if task == "state":
                result["probs"] = [o["probs"][1] for o in scores]
                result["digit_mass"] = sum(o["digit_mass"] for o in scores) / 10
                result["tokens"] = sum(o["tokens"] for o in scores)
            else:
                result.update(scores[0])
            print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
