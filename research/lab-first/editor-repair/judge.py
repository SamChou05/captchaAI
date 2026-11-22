"""Blind Qwen comparison of whole repaired photos in both display orders."""

import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import generate, load
from PIL import Image

QUESTION = "Which version of this photograph looks more natural, with fewer visible defects such as broken lines, misshapen structures, blur or repeated texture? Judge photographic quality. A. First image. B. Second image. Choose one. Reply with only A or B."


def predict(model, processor, images):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": QUESTION},
            ],
        }
    ]
    msg = processor.apply_chat_template(
        messages, enable_thinking=False, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=msg, images=images, return_tensors="mlx")
    assert len(inputs["image_grid_thw"]) == 2
    logits = (
        model(
            inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            logits_to_keep=1,
        )
        .logits[0, -1]
        .astype(mx.float32)
    )
    ids = [processor.tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    assert all(len(x) == 1 for x in ids)
    values = logits[mx.array([s[0] for s in ids])]
    return mx.softmax(values)[0].item()


def pairs(uid, selected):
    filename = uid + ".png"
    ref = Path("aligned", filename)
    baseline = Path("test", "images", filename)
    folder = Path("renders", uid)
    automatic = selected["automatic"]
    auto = baseline if automatic == "input" else folder / (automatic + ".png")
    point = folder / (selected["point"] + "_0.png")
    expert = folder / "human_mask.png"
    return {
        "source_vs_input": (ref, baseline),
        "auto_vs_input": (auto, baseline),
        "tap_vs_auto": (point, auto),
        "mask_vs_auto": (expert, auto),
    }


def co_pairs(uid, selected):
    folder = Path("corenders", uid)
    human, pal, qwen, initial = [
        folder / (k + ".png") for k in ("human", "pal", "qwen", "input")
    ]
    return {
        "tap_vs_input": (human, initial),
        "pal_vs_input": (pal, initial),
        "qwen_vs_input": (qwen, initial),
        "tap_vs_pal": (human, pal),
        "tap_vs_qwen": (human, qwen),
    }


def main(weights, co):
    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(weights)
    selected = None if co else json.loads(Path("result.json").read_text())["winners"]
    records = map(
        json.loads,
        Path("clicks.jsonl" if co else "manifest.jsonl").read_text().splitlines(),
    )
    comparison = co_pairs if co else pairs
    path = Path("cojudge.jsonl" if co else "qwen.jsonl")
    done = (
        {json.loads(s)["id"] for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with path.open("a") as f:
        for r in records:
            if r.get("split", "test") != "test" or r["id"] in done:
                continue
            rec = {"id": r["id"]}
            for key, filenames in comparison(r["id"], selected).items():
                imgs = [Image.open(p).convert("RGB") for p in filenames]
                equal = np.array_equal(*[np.asarray(im) for im in imgs])
                if equal:
                    probs = [0.5, 0.5]
                else:
                    probs = [
                        predict(model, processor, imgs),
                        1 - predict(model, processor, imgs[::-1]),
                    ]
                    mx.clear_cache()
                rec[key] = {"p": probs, "identical": equal}
            print(json.dumps(rec, allow_nan=False), file=f, flush=True)


POINT_QUESTION = "Inspect the generated image for a local visual defect such as a malformed object, a broken line, unnatural texture or an inconsistent structure. Where would you fix the single most noticeable defect? Give your best point even if the image seems fine. Use x,y coordinates from 0 to 1000 relative to image width and height, origin top left. Answer only x,y as two integers."


def point(checkpoint):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(checkpoint)
    msg = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": POINT_QUESTION}],
        }
    ]
    prompt = proc.apply_chat_template(
        msg, enable_thinking=False, tokenize=False, add_generation_prompt=True
    )
    path = Path("coqpoints.jsonl")
    done = (
        {json.loads(s)["id"] for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with path.open("a") as f:
        for file in sorted(Path("coimages").glob("*.png")):
            if file.stem in done:
                continue
            im = Image.open(file).convert("RGB").resize((512, 512))
            result = generate(
                model,
                proc,
                prompt=prompt,
                image=[im],
                max_tokens=24,
                temperature=0,
                verbose=False,
            )
            m = re.search(r"(\d+)\s*,\s*(\d+)", result.text)
            assert m, result.text
            point = [int(m[1]) / 1000, int(m[2]) / 1000]
            assert all(0 <= x <= 1 for x in point)
            print(json.dumps({"id": file.stem, "point": point}), file=f, flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    if "--point" in sys.argv:
        point(sys.argv[1])
    else:
        main(sys.argv[1], "--co" in sys.argv)
