"""Cache frozen Qwen activations for exact LoRA tuning of the final language block."""

import collections
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

WEIGHTS = Path(
    os.environ.get("COUNT_STUDENT_WEIGHTS", "/private/tmp/lab-first/humor/qwen")
)
SOURCE = Path(os.environ.get("COUNT_IMAGE_ROOT", "/private/tmp/lab-first/counting"))
BUNDLE = Path(__file__).resolve().parents[1] / "transfer" / "cases.npz"
CACHE = Path("cache")
DEVICE = "mps"
SUFFIX = " Respond with a single digit from 0 to 9. Use 0 if none are visible and 9 for nine or more."


def load():
    torch.set_num_threads(2)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            WEIGHTS,
            dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .requires_grad_(False)
        .eval()
        .to(DEVICE)
    )
    proc = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True, use_fast=True)
    digits = [
        proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)
    ]
    assert all(len(v) == 1 for v in digits)
    return model, proc, [v[0] for v in digits]


def rows():
    with np.load(BUNDLE) as d:
        return [
            {
                "id": key,
                "split": split,
                "question": text,
                "image_path": f"images/{key}.png",
            }
            for key, split, text in zip(d["id"], d["split"], d["question"], strict=True)
        ]


def format_question(proc, v):
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": v + SUFFIX}],
        }
    ]
    return proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def prepare(proc, batch, image_root=SOURCE):
    pictures = [
        Image.open(image_root / x["image_path"])
        .convert("RGB")
        .resize((336, 336), Image.Resampling.LANCZOS)
        for x in batch
    ]
    text = [format_question(proc, x["question"]) for x in batch]
    inp = proc(text=text, images=pictures, return_tensors="pt")
    return inp.to(DEVICE)


def batches(proc, records, n=3):
    groups = collections.defaultdict(list)
    for x in records:
        length = len(proc.tokenizer.encode(format_question(proc, x["question"])))
        groups[length].append(x)
    for group in groups.values():
        for i in range(0, len(group), n):
            yield group[i : i + n]


def last_block(model):
    return model.model.language_model.layers[-1]


@torch.no_grad()
def encode(cases, cache=CACHE, image_root=SOURCE):
    cache.mkdir(exist_ok=True)
    model, proc, digits = load()
    core = model.model.language_model
    layer = last_block(model)
    weights = {
        "block": {k: t.cpu() for k, t in layer.state_dict().items()},
        "norm": core.norm.weight.cpu(),
        "head": model.lm_head.weight[digits].cpu(),
        "config": core.config.to_dict(),
    }
    torch.save(weights, cache / "suffix.pt")
    tmp = {}

    def capture(m, args, kwargs):
        inputs = args[0] if len(args) else kwargs["hidden_states"]
        tmp["tail"] = inputs[:, -1:, :].cpu()
        co, si = kwargs["position_embeddings"]
        tmp["cos"] = co[:, :, -1:, :].transpose(0, 1).cpu()
        tmp["sin"] = si[:, :, -1:, :].transpose(0, 1).cpu()

    layer.register_forward_pre_hook(capture, with_kwargs=True)
    start = time.monotonic()
    n = 0
    for batch in batches(proc, cases):
        paths = [cache / (r["id"] + ".npz") for r in batch]
        if all(file.exists() for file in paths):
            continue
        inp = prepare(proc, batch, image_root)
        pred = model(**inp, logits_to_keep=1, use_cache=True)
        logits = pred.logits[:, -1]
        tmp["logits"] = logits[:, digits].cpu()
        tmp["digit_mass"] = logits.float().softmax(-1)[:, digits].sum(-1).cpu()
        kv = pred.past_key_values.layers[-1]
        tmp["keys"] = kv.keys.cpu()
        tmp["values"] = kv.values.cpu()
        for i, f in enumerate(paths):
            data = {key: value[i].numpy() for key, value in tmp.items()}
            assert all(np.isfinite(a).all() for a in data.values())
            np.savez(f, **data)
        n += len(batch)
        del pred, inp
        if n % 30 <= 2:
            torch.mps.empty_cache()
            print(n, round(time.monotonic() - start, 2), flush=True)
    print("done", n, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    encode(rows())
