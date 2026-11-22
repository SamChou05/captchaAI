"""Ask Qwen3.5-9B for sequence preferences and event-order diagnostics."""

import itertools
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from video import read

PAIRS = list(itertools.combinations(range(4), 2))


def message(question, assets):
    content = [{"type": "video"} for _ in assets] + [{"type": "text", "text": question}]
    return [{"role": "user", "content": content}]


class Qwen:
    def __init__(self, name):
        self.model, self.proc = load(name)
        self.cache = {}

    def encode(self, path, mode):
        k = (path, mode)
        if k not in self.cache:
            n = 2 if mode == "ends" else 8
            self.cache[k] = list(
                read(str(Path(path).resolve().with_suffix("")), n, (256, 160))
            ) + [None]
        return self.cache[k]

    def query(self, assets, prompt, answers):
        msg = message(prompt, assets)
        text = self.proc.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        toks = [
            self.proc.tokenizer.encode(t, add_special_tokens=False) for t in answers
        ]
        assert all(len(t) == 1 for t in toks)
        inputs = self.proc(
            text=text,
            videos=[s[0] for s in assets],
            video_metadata=[s[1] for s in assets],
            return_tensors="mlx",
        )
        images = inputs["pixel_values_videos"]
        grid = inputs["video_grid_thw"]
        if any(s[2] is None for s in assets):
            vecs = self.model.vision_tower(
                images.astype(self.model.vision_tower.patch_embed.proj.weight.dtype),
                grid,
            )[0]
            assert vecs.shape[0] % len(assets) == 0
            sections = mx.split(vecs, len(assets), axis=0)
            for s, v in zip(assets, sections):
                s[2] = v
        output = self.model(
            inputs["input_ids"],
            pixel_values=images,
            video_grid_thw=grid,
            cached_image_features=mx.concatenate([s[2] for s in assets]),
            logits_to_keep=1,
        )
        scores = output.logits[0, -1, :].astype(mx.float32)[
            mx.array([t[0] for t in toks])
        ]
        return mx.softmax(scores, axis=0).tolist()


def state(a, b):
    return f"""You are identifying visible actions in a clip. Action X: {a}. Action Y: {b}. Decide what occurred. A: both, X then Y. B: both, Y then X. C: only X. D: only Y. E: both but simultaneous or order unclear. F: neither is clearly shown. Report one letter only."""


def single(prompt):
    return f"""Requested sequence: {prompt} Does the subject actually do both actions in the specified order? A: both actions occur in order. B: only one action occurs or both occur without the requested order. C: neither action occurs. Respond with A, B or C only."""


def compare(prompt):
    return f"""Compare the first and second videos for the requested action sequence. Request: {prompt} Which video better shows the subject doing both requested actions in the stated order? Consider what is visible and whether the second action follows the first. Reply with one letter only. A: first video. B: second video. C: tied, both equally good or equally poor."""


def pointwise(model, row, flip):
    a, b = row["actions"][::-1] if flip else row["actions"]
    items = []
    for v in row["clips"]:
        path = v["local"]
        full = model.encode(path, "full")
        end = model.encode(path, "ends")
        p = model.query([full], single(row["prompt"]), "ABC")
        q = model.query([full], state(a, b), "ABCDEF")
        if flip:
            q = [q[k] for k in [1, 0, 3, 2, 4, 5]]
        e = model.query([end], single(row["prompt"]), "ABC")
        info = full[1]
        items.append(
            {
                "match": p,
                "actions": q,
                "ends": e,
                "seconds": info["frame_count"] / info["fps"],
            }
        )
    return items


def paired(model, row, _):
    clips = [model.encode(v["local"], "full") for v in row["clips"]]
    question = compare(row["prompt"])
    decisions = []
    for i, j in PAIRS:
        one = model.query([clips[i], clips[j]], question, "ABC")
        two = model.query([clips[j], clips[i]], question, "ABC")
        decisions.append([one, two])
    return decisions


def main(path, pairs):
    net = Qwen(path)
    dst = Path("qwen_pairs.jsonl" if pairs else "qwen_point.jsonl")
    fn = paired if pairs else pointwise
    complete = (
        {json.loads(line)["case"] for line in dst.read_text().splitlines()}
        if dst.is_file()
        else set()
    )
    rows = json.loads(Path("panel.json").read_text())
    flip = np.random.default_rng(31588).integers(2, size=len(rows))
    start = time.monotonic()
    with dst.open("a") as out:
        for row in rows:
            key = row["case"]
            if key in complete:
                continue
            net.cache.clear()
            value = fn(net, row, bool(flip[key]))
            print(json.dumps({"case": key, "scores": value}), file=out, flush=True)
            if key % 5 == 0:
                print(key, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--pairs" in sys.argv)
