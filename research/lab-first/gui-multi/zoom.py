"""Exploratory verifier sensitivity after the paired-ring prompt produced mostly NO."""

import json
import sys
import zipfile
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

from analyze import read
from dataset import ARCHIVE, cohort, inside
from infer import mark, read_image

PROMPT = """The first image is the current computer screen. The second is a magnification of the proposed click. The red circle marks the SAME location in both images. Rate the usefulness of clicking the control at the center of that circle as the next step toward the task. Several different actions may be useful. Give a single digit from 0 (completely wrong) to 9 (clearly useful)."""


def center(box):
    return [box[0] + box[2] / 2, box[1] + box[3] / 2]


def main():
    model, proc = load(sys.argv[1])
    model.eval()
    token_ids = [
        proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)
    ]
    assert all(len(v) == 1 for v in token_ids)
    token_ids = mx.array([v[0] for v in token_ids])
    qwen_run = len(sys.argv) > 2 and sys.argv[2] == "qwen"
    actor = read("predictions.jsonl" if qwen_run else "owl.jsonl")
    output = Path("qwen_ratings.jsonl" if qwen_run else "ratings.jsonl")
    known = read(output) if output.exists() else {}
    count = 0
    with zipfile.ZipFile(ARCHIVE) as z, output.open("a", buffering=1) as out:
        for row in cohort(z):
            k = row["id"]
            if not qwen_run and not row["multi"]:
                continue
            point = actor[k, "actor"]
            points = {}
            if point and not any(inside(point, b) for b in row["orig"]):
                points["actor"] = point
            if not qwen_run and row["distinct"]:
                points["alternative"] = center(row["alt"][0])
                points["original"] = center(row["anchor"])
            for mode, pos in points.items():
                if (k, mode) in known:
                    continue
                im = read_image(z, k)
                x, y = round(pos[0] * im.width), round(pos[1] * im.height)
                crop = im.crop((x - 120, y - 54, x + 120, y + 54)).resize(
                    (480, 216), Image.Resampling.LANCZOS
                )
                mark(im, pos, "red")
                mark(crop, [0.5, 0.5], "red")
                task = (
                    "Task: "
                    + str(row["goal"])
                    + "\nRecent completed steps:\n"
                    + "\n".join(map(str, row["history"]))
                    + "\n"
                )
                p = apply_chat_template(
                    proc,
                    model.config,
                    task + PROMPT,
                    num_images=2,
                    enable_thinking=False,
                )
                p += "Usefulness rating (0-9): "
                stats = None
                for part in stream_generate(
                    model,
                    proc,
                    p,
                    image=[im, crop],
                    max_tokens=1,
                    enable_thinking=False,
                    temperature=0,
                ):
                    if stats is None:
                        vals = part.logprobs.reshape(-1)[token_ids].astype(mx.float32)
                        stats = dict(
                            answer=float(
                                (mx.softmax(vals) * mx.arange(10)).sum().item()
                            ),
                            digits_mass=float(mx.exp(vals).sum().item()),
                            input_tokens=int(part.prompt_tokens),
                        )
                assert stats and stats["input_tokens"] > 100
                out.write(json.dumps(dict(id=k, mode=mode, **stats)) + "\n")
                count += 1
                if count % 20 == 0:
                    print(count, flush=True)


if __name__ == "__main__":
    main()
