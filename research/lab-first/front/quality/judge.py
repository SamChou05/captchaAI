"""Score blinded pairs of candidates from identically sized reference and render tiles."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import ROOT, selected

FRAMES = {"orbit": [0, 60, 120, 180], "short": [0, 16, 32, 48], "single": [0, 0, 0, 0]}
TASK = "The large image at left is the reference photo. On the right are two rows. The top row (A) and bottom row (B) each show four frames from a video of a different generated 3D model, rendered grey. Which video reflects the shape of the object in the photo? Consider the entire geometry including proportions, connected parts, holes, and unwanted or missing structure. Ignore texture, color, lighting and material. Answer only A or B."


def order(s, i, j):
    return hashlib.sha256(f"{s}_{i}_{j}".encode()).digest()[0] % 2


def tile(path, side):
    with Image.open(path) as im:
        return im.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)


def layout(s, i, j, mode, side):
    sheet = Image.new("RGB", (6 * side, 2 * side), "white")
    sheet.paste(tile(ROOT / "inputs" / (s + ".png"), 2 * side))
    for row, model in enumerate([i, j]):
        for col, f in enumerate(FRAMES[mode]):
            frame = tile(ROOT / "frames" / f"{s}_{model}" / (str(f) + ".png"), side)
            sheet.paste(frame, ((2 + col) * side, row * side))
    return sheet


def inputs(modes):
    for label in modes:
        mode = label.removesuffix("_rev")
        for s in selected():
            for i, j in itertools.combinations(range(4), 2):
                flip = bool(order(s, i, j)) != label.endswith("_rev")
                a, b = (j, i) if flip else (i, j)
                yield f"{s}_{i}_{j}_{label}", flip, (s, a, b, mode)


def main(checkpoint, name, modes):
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate, load

    model, proc = load(checkpoint)
    prompt = apply_chat_template(
        proc, model.config, TASK, num_images=1, enable_thinking=False
    )
    codes = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    assert all(len(c) == 1 for c in codes)
    tokens = mx.array([c[0] for c in codes])
    src = ROOT / (name + ".jsonl")
    done = (
        {json.loads(s)["id"] for s in src.read_text().splitlines()}
        if src.exists()
        else set()
    )
    work = [(k, flip, info) for k, flip, info in inputs(modes) if k not in done]
    size = 4 if name == "qwen" else 1
    side = 128 if name == "qwen" else 192
    with src.open("a") as fp:
        for start in range(0, len(work), size):
            batch = work[start : start + size]
            images = [layout(*info, side) for k, flip, info in batch]
            if name == "qwen":
                x = proc(text=[prompt] * len(batch), images=images, return_tensors="np")
                data = {k: mx.array(y) for k, y in x.items() if k != "attention_mask"}
                z = model(**data, logits_to_keep=1).logits[:, -1, :].astype(mx.float32)
            else:
                z = (
                    generate(
                        model,
                        proc,
                        prompt,
                        image=images,
                        max_tokens=1,
                        verbose=False,
                        temperature=0,
                    )
                    .logprobs.reshape((1, -1))
                    .astype(mx.float32)
                )
            logp = (z[:, tokens] - mx.logsumexp(z, axis=-1, keepdims=True)).tolist()
            for (k, flip, _), vec in zip(batch, logp, strict=True):
                print(
                    json.dumps({"id": k, "logp": vec[::-1] if flip else vec}),
                    file=fp,
                    flush=True,
                )
            mx.clear_cache()


def make_packet():
    from PIL import ImageDraw

    folder = ROOT / "packet"
    folder.mkdir(exist_ok=True)
    ids = {}
    for idx, s in enumerate(
        sorted(selected(), key=lambda p: hashlib.sha256(("seq" + p).encode()).digest()),
        1,
    ):
        name = f"Q{idx:02d}"
        order = sorted(
            range(4), key=lambda i: hashlib.sha256(f"{s}-{i}-reader".encode()).digest()
        )
        size = 128
        img = Image.new("RGB", (6 * size + 20, 4 * size), "white")
        img.paste(tile(ROOT / "inputs" / (s + ".png"), 2 * size), (0, size))
        draw = ImageDraw.Draw(img)
        draw.text((2, 7), name, fill="black")
        for j, m in enumerate(order):
            draw.text((2 * size + 6, j * size + size // 2), "ABCD"[j], fill="black")
            for k, f in enumerate(FRAMES["orbit"]):
                img.paste(
                    tile(ROOT / "frames" / f"{s}_{m}" / f"{f}.png", size),
                    ((2 + k) * size + 20, j * size),
                )
        img.save(folder / (name + ".jpg"), quality=92)
        ids[name] = [s, order]
    (ROOT / "reader_key.json").write_text(json.dumps(ids))
    (folder / "instructions.txt").write_text(
        "For each Q01.jpg through Q64.jpg, the color photo on the left is the reference. Each of four rows A, B, C, D on the right shows four views around one generated 3D object. Rank the four candidates best to worst by the question “Which video reflects the shape of the object in the photo?” Consider all views. Ignore color and material. Use your own judgment. Write one line per sheet, e.g. Q01,ADBC. Guess when unsure.\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--packet"]:
        make_packet()
        sys.exit()
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("name", choices=["qwen", "gemma"])
    p.add_argument("modes", nargs="+")
    a = p.parse_args()
    main(a.checkpoint, a.name, a.modes)
