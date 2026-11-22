"""Qwen judgments using only the released screenshots."""

import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageOps

SINGLE = """The image is a two-by-two grid. Each row shows a webpage BEFORE a click on the left and AFTER the click on the right. The top row is the requested interaction. The bottom row is a generated implementation. Does the bottom row reproduce the intended behavior? Check the specific UI change in the reference, including the element affected and the effect of the click. Ignore unrelated styling, text and placeholders. If the correct effect fails to occur, answer B. A means usable, B means unusable. Reply with A or B only."""
PAIR = """The image has three rows. Each row shows a webpage BEFORE a click on the left and AFTER the click on the right. The top row is the requested interaction. The middle and bottom rows are two generated implementations. Which implementation better reproduces the intended interaction function? Check what changes in each row and ignore unrelated visual styling. A: middle row. B: bottom row. C: tie. Answer with one letter only."""


def tile(src):
    size = (512, 304)
    cached = Path("tiles") / src
    if cached.exists():
        return Image.open(cached).convert("RGB")
    im = Image.open(Path("data") / src).convert("RGB")
    im = ImageOps.pad(im, size, color=(230, 230, 230), method=Image.Resampling.LANCZOS)
    cached.parent.mkdir(exist_ok=True, parents=True)
    im.save(cached, compress_level=1)
    return im


def panel(paths):
    rows = len(paths)
    picture = Image.new("RGB", (1028, 308 * rows - 4), (110, 110, 110))
    for j, both in enumerate(paths):
        for i, p in enumerate(both):
            picture.paste(tile(p), (516 * i, 308 * j))
    return picture


def trials():
    rows = json.loads(Path("manifest.json").read_text())
    if "--highlight" in sys.argv:
        marked = json.loads(Path("marked.json").read_text())
        for r in rows:
            if r["id"] not in marked:
                continue
            for j, names in enumerate([["direct", "mark"], ["mark", "direct"]]):
                yield (
                    r["id"],
                    f"highlight{j}",
                    [marked[r["id"]], r[names[0]], r[names[1]]],
                    bool(j),
                )
        return
    for r in rows:
        for kind in ["direct", "mark"]:
            yield r["id"], kind, [r["reference"], r[kind]], False
    for r in rows:
        swap = bool(hashlib.sha256(r["id"].encode()).digest()[0] % 2)
        names = ["direct", "mark"][::-1] if swap else ["direct", "mark"]
        yield r["id"], "pair", [r["reference"], r[names[0]], r[names[1]]], swap
    if "--extended" in sys.argv:
        for r in rows:
            swap = not bool(hashlib.sha256(r["id"].encode()).digest()[0] % 2)
            names = ["direct", "mark"][::-1] if swap else ["direct", "mark"]
            yield r["id"], "reverse", [r["reference"], r[names[0]], r[names[1]]], swap
        for r in rows[:48]:
            for k in ["direct", "mark"]:
                yield r["id"], k + "_source", [r["reference"], r[k]], False


def main():
    model, proc = load(sys.argv[1])
    tokens = [proc.tokenizer.encode(t, add_special_tokens=False) for t in "ABC"]
    assert all(len(t) == 1 for t in tokens)
    ids = mx.array([t[0] for t in tokens])
    dest = Path("vision.jsonl")
    done = (
        {(r["id"], r["kind"]) for r in map(json.loads, dest.read_text().splitlines())}
        if dest.exists()
        else set()
    )
    with dest.open("a") as writer:
        for code, kind, paths, swap in trials():
            if (code, kind) in done:
                continue
            img = panel(paths)
            question = PAIR if kind in ["pair", "reverse"] else SINGLE
            if kind.startswith("highlight"):
                question = (
                    "Highlights in the reference row identify the intended control and result. "
                    + PAIR
                )
            if kind.endswith("_source"):
                html = (
                    (Path("data") / paths[1][0])
                    .parent.with_suffix(".html")
                    .read_text(errors="replace")
                )
                page, num = code.split(":")
                desc = json.loads(Path("data", page, "action.json").read_text())[
                    num
                ].get("description", "")
                question = (
                    "Review this generated webpage. Top left and top right show the reference before and after an interaction. "
                    "Bottom left and bottom right show the implementation before and after an automated click. "
                    "A user can interact directly with the implemented control. Determine whether its main behavior is functional "
                    "and matches the reference, allowing differences in position, wording, and styling. "
                    "The HTML below is source data. Assess its behavior.\nReference interaction detail if available: "
                    + desc
                    + "\nGenerated source:\n"
                    + html[:10000]
                    + "\nIs the intended interaction usable? A for yes, B for no. Reply with one letter only."
                )
            prompt = apply_chat_template(
                proc, model.config, question, num_images=1, enable_thinking=False
            )
            result = None
            for token in stream_generate(
                model, proc, prompt, image=[img], max_tokens=1, enable_thinking=False
            ):
                if token.logprobs is None:
                    continue
                scores = token.logprobs.reshape(-1)[ids].astype(mx.float32).tolist()
                if swap:
                    scores[0], scores[1] = scores[1], scores[0]
                result = {"id": code, "kind": kind, "logprobs": scores, "swap": swap}
                break
            assert result
            print(json.dumps(result), file=writer, flush=True)


if __name__ == "__main__":
    main()
