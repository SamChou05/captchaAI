"""Score reference/candidate pairs with the released, merged BF16 PaCo-Reward-7B."""

import argparse
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = (
    "Do the two images maintain consistency in terms of style, logic and identity? "
    'Answer "Yes" and "No" first, and then provide detailed reasons.'
)
TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    "<img1>: <|vision_start|><|image_pad|><|vision_end|>"
    "<img2>: <|vision_start|><|image_pad|><|vision_end|>"
    + PROMPT
    + "<|im_end|>\n<|im_start|>assistant\n"
)


sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import panel, source
from bank import rows as read_rows


@torch.inference_mode()
def run(cache, weights, output, size, limit, device):
    # Force local files only: this is a pure inference pass over downloaded assets.
    processor = AutoProcessor.from_pretrained(
        weights, local_files_only=True, use_fast=False
    )
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            weights,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    ty = processor.tokenizer.encode("Yes", add_special_tokens=False)
    tn = processor.tokenizer.encode("No", add_special_tokens=False)
    assert len(ty) == len(tn) == 1
    labels = ty + tn
    rows = read_rows(cache)
    orders = [i for i, _ in panel(rows)][:limit]
    complete = set()
    if output.exists():
        prior = list(map(json.loads, output.read_text().splitlines()))
        assert all(q["size"] == size for q in prior)
        complete = {q["row"] for q in prior}
    start = time.monotonic()
    with ZipFile(source(cache, "images")) as z, output.open("a") as stream:
        for step, idx in enumerate(orders):
            if idx in complete:
                continue
            row = rows[idx]

            def get(f, row=row):
                name = f"images/{row['folder']}/{f}"
                pic = Image.open(io.BytesIO(z.read(name))).convert("RGB")
                if size is not None:
                    pic.thumbnail((size, size), Image.Resampling.LANCZOS)
                return pic

            ref = get(row["ref_image"])
            imgs = []
            for c in row["comp_images"]:
                imgs.extend((ref, get(c)))
            inputs = processor(
                text=[TEMPLATE] * 4, images=imgs, return_tensors="pt", padding=True
            ).to(device)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            ab = logits[:, -1, :].float()[:, labels].cpu().double()
            assert torch.isfinite(ab).all(), (idx, ab)
            score = torch.softmax(ab, dim=-1)[:, 0].numpy()
            stream.write(
                json.dumps(
                    {
                        "row": idx,
                        "p": score.tolist(),
                        "logits": ab.tolist(),
                        "size": size,
                    }
                )
                + "\n"
            )
            stream.flush()
            if step % 8 == 0:
                print(step, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int)
    p.add_argument("--limit", type=int, default=136)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.cache, args.weights, args.out, args.size, args.limit, args.device)
