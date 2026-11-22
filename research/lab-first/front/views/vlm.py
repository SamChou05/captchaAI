"""Local Qwen3.5-9B picks one familiar view in an original image triplet."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

PROMPT = (
    "These are three views of the same object. Which single picture shows the "
    "most familiar view, so that another person seeing only that picture "
    "could recognize the object as quickly as possible? Choose A for left, "
    "B for middle, or C for right. Reply with the letter only."
)


KNOWN = (
    "For a catalog showing a {category}, select the single view where "
    "someone could identify it most easily. Consider which parts are "
    "visible and whether the shape is clear. These are three views of the "
    "same {category}. Choose A for left, B for middle, or C for right. "
    "Reply with the letter only."
)


def present(row, known):
    order = list(itertools.permutations(range(3)))[
        int(hashlib.sha256(row["key"].encode()).hexdigest(), 16) % 6
    ]
    if known:
        order = order[1:] + order[:1]
    panel = Image.new("RGB", (780, 256), "gray")
    for slot, index in enumerate(order):
        path = Path("images") / f"{row['mesh']}_{row['cameras'][index]}.jpg"
        with Image.open(path) as image:
            assert image.size == (256, 256)
            panel.paste(image.convert("RGB"), (262 * slot, 0))
    return panel, order


def main(path, known=False):
    model, proc = load(path)
    prompt = apply_chat_template(proc, model.config, PROMPT, num_images=1, enable_thinking=False)
    ids = [proc.tokenizer.encode(x, add_special_tokens=False) for x in "ABC"]
    assert all(len(x) == 1 for x in ids)
    tokens = mx.array([x[0] for x in ids])
    name = "known" if known else "vlm"
    saved = Path(name + ".jsonl")
    done = (
        {r["key"] for r in map(json.loads, saved.read_text().splitlines())}
        if saved.exists()
        else set()
    )
    with saved.open("a") as out:
        for r in map(json.loads, Path("sample.jsonl").read_text().splitlines()):
            if r["key"] in done:
                continue
            shown, order = present(r, known)
            if known:
                text = KNOWN.format(category=r["mesh"].rsplit("_", 1)[0].replace("_", " "))
                prompt = apply_chat_template(
                    proc, model.config, text, num_images=1, enable_thinking=False
                )
            lp = None
            for part in stream_generate(
                model, proc, prompt, image=[shown], max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    lp = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
            assert lp is not None
            scores = [lp[order.index(i)] for i in range(3)]
            print(json.dumps({"key": r["key"], name: scores}), file=out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--known" in sys.argv)
