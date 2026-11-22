"""Compare both box orders using the local base Qwen2.5-VL-3B."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from packet import QUESTIONS
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def item(row, pics, with_image, flip):
    order = [1, 0] if flip else [0, 1]
    content = []
    ims = []
    for side, h in zip("AB", order):
        name = row["cats"][h]
        content.append({"type": "text", "text": f"Object {side}: {name}."})
        if with_image:
            content.append({"type": "image"})
            ims.append(pics[row["ids"][h]])
    question = QUESTIONS[row["concept"]]
    if with_image:
        question = "Consider the objects outlined in green. " + question
    question += " Answer A for the first object, B for the second, C if roughly equal, or D if unclear. Respond with one letter only."
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}], ims


@torch.inference_mode()
def run(modeldir):
    data = json.loads(Path("queries.json").read_text())
    pics = {p.stem: Image.open(p).convert("RGB") for p in Path("boxed").iterdir()}
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device", device, flush=True)
    net = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            modeldir,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .to(device)
        .eval()
    )
    proc = AutoProcessor.from_pretrained(
        modeldir, use_fast=False, local_files_only=True
    )
    proc.tokenizer.padding_side = "right"
    tokens = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(q) == 1 for q in tokens)
    head = net.lm_head.weight[torch.tensor([t[0] for t in tokens], device=device)].T
    for mode in ("image", "name"):
        values = []
        for start in range(0, len(data), 4):
            rows = data[start : start + 4]
            parts = []
            photos = []
            for q in rows:
                for flip in (False, True):
                    messages, imgs = item(q, pics, mode == "image", flip)
                    parts.append(
                        proc.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                    )
                    photos.extend(imgs)
            batch = proc(
                text=parts, images=photos or None, padding=True, return_tensors="pt"
            ).to(device)
            hs = net.model(**batch, use_cache=False).last_hidden_state
            last = batch["attention_mask"].long().sum(-1) - 1
            vec = hs[torch.arange(len(last), device=device), last]
            logits = (vec @ head).float().cpu().numpy()
            assert np.isfinite(logits).all()
            values.append(logits.reshape(len(rows), 2, 4))
            if start % 64 == 0:
                print(mode, start, flush=True)
        np.savez_compressed("qwen_" + mode + ".npz", logits=np.concatenate(values))


if __name__ == "__main__":
    run(sys.argv[1])
