"""Score blinded captions using a published New Yorker humor reward model."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModel, AutoProcessor


def prompt(caption):
    return (
        "Write a funny one-line caption for this New Yorker-style cartoon.\n\n"
        f"Candidate caption: {caption}\n\n"
        "Judge how funny this caption is for the cartoon."
    )


@torch.inference_mode()
def run(source, output):
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device", device, flush=True)
    base = AutoModel.from_pretrained(
        "qwen",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    net = (
        PeftModel.from_pretrained(base, "rm/backbone_adapter", local_files_only=True)
        .merge_and_unload()
        .eval()
        .to(device)
    )
    head = torch.nn.Linear(2048, 1, bias=False, dtype=torch.bfloat16)
    head.load_state_dict(
        torch.load("rm/reward_head.pt", weights_only=True, map_location="cpu")
    )
    head = head.to(device)
    proc = AutoProcessor.from_pretrained(
        "qwen",
        min_pixels=28 * 28 * 16,
        max_pixels=28 * 28 * 256,
        use_fast=False,
        local_files_only=True,
    )
    proc.tokenizer.padding_side = "right"
    hidden = {}
    cases = json.loads(source.read_text())
    answers = {}
    for row in cases:
        cid = str(row["contest"])
        im = Image.open("images/" + cid + ".jpg").convert("RGB")
        texts = []
        for caption in row["captions"]:
            turn = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt(caption)},
                    ],
                }
            ]
            texts.append(
                proc.apply_chat_template(
                    turn, tokenize=False, add_generation_prompt=False
                )
            )
        values = []
        states = []
        for j in range(0, len(texts), 4):
            batch = texts[j : j + 4]
            inp = proc(
                text=batch, images=[im] * len(batch), padding=True, return_tensors="pt"
            ).to(device)
            scores = net(**inp, use_cache=False).last_hidden_state
            idx = inp["attention_mask"].long().sum(dim=1) - 1
            rep = scores[torch.arange(len(batch), device=device), idx]
            val = head(rep).float().flatten()
            assert val.isfinite().all()
            values += val.tolist()
            states.append(rep.float().cpu().numpy())
        answers[cid] = values
        hidden[cid] = np.concatenate(states)
        print(len(answers), "ready", flush=True)

    output.write_text(json.dumps(answers))
    np.savez_compressed(output.with_suffix(".npz"), **hidden)


if __name__ == "__main__":
    run(*[Path(s) for s in sys.argv[1:]])
