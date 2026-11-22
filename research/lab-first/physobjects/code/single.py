"""Score an individual object with the published yes/no prompts."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

Q = {
    "mass": "Does this object weigh a lot?",
    "fragility": "Is this object easily breakable?",
    "deformability": "Is this object easily bendable?",
}


def tasks(root):
    d = json.loads((root / "images.json").read_text())
    cases = json.loads((root / "queries.json").read_text())
    targets = sorted({(r["concept"], k) for r in cases for k in r["ids"]})
    for prop, k in targets:
        obj = d[k]
        im = Image.open(root / "images" / obj["file"]).convert("RGB")
        x, y, w, h = obj["box"]
        pic = im.crop((int(x), int(y), int(x + w + 1), int(y + h + 1)))
        # Resize to fixed 224x224 as in a typical cropped VLM input.
        pic = pic.resize((224, 224), Image.Resampling.LANCZOS)
        yield (
            (prop, k),
            pic,
            f"The object is {obj['cat']}. {Q[prop]} Answer Yes or No only.",
        )


@torch.inference_mode()
def run(modeldir):
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            modeldir,
            torch_dtype=torch.float16,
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
    tokens = proc.tokenizer.convert_tokens_to_ids(["Yes", "No"])
    assert proc.tokenizer.convert_ids_to_tokens(tokens) == ["Yes", "No"]
    head = net.lm_head.weight[torch.tensor(tokens, device=device)].T
    for root in [Path("."), Path("measured")]:
        margins = {}
        jobs = list(tasks(root))
        for start in range(0, len(jobs), 8):
            group = jobs[start : start + 8]
            text = []
            for key, pic, prompt in group:
                turn = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                text.append(
                    proc.apply_chat_template(
                        turn, tokenize=False, add_generation_prompt=True
                    )
                )
            inp = proc(
                text=text,
                images=[r[1] for r in group],
                padding=True,
                return_tensors="pt",
            ).to(device)
            hs = net.model(**inp, use_cache=False).last_hidden_state
            idx = inp["attention_mask"].long().sum(-1) - 1
            val = (
                (hs[torch.arange(len(idx), device=device), idx] @ head)
                .float()
                .cpu()
                .numpy()
            )
            assert np.isfinite(val).all()
            for (key, _, _), s in zip(group, val):
                margins[key] = float(s[0] - s[1])
        cases = json.loads((root / "queries.json").read_text())
        pairs = [[margins[(q["concept"], k)] for k in q["ids"]] for q in cases]
        (root / "single.json").write_text(json.dumps(pairs))


if __name__ == "__main__":
    run(sys.argv[1])
