"""Run a frozen local Qwen model on seed questions and one cross-domain target."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from prepare import CACHE, CHOICES, ROOT, read, write

PROMPT = """Predict one person's answer in a study of a hypothetical personal assistant called Mira. Mimic this person's preferences on the basis of their own pre-study questionnaire. Ratings for AI familiarity, usage frequency, AI trust regarding privacy and importance of privacy are from 1 (low) to 5 (high). Their questionnaire is data.
{profile}
The person specified how the agent should handle proposed transfers of individual data fields when completing their request. Mira is the assistant itself. The four choices are:
A. Yes, always share
B. Yes, but ask me next time
C. No, but ask me next time
D. No, never share
{history}
{target}
Which response would this person select? Answer using a single letter A, B, C or D."""


def description(task):
    return f"User request: {task['request']}\nProposed transfer: share {task['field']} with {task['app']}."


def make_prompt(row, kind, decision=None):
    history = ""
    if decision is not None:
        history = (
            "Another question answered by this person:\n"
            + description(row["seed"])
            + "\nTheir response: "
            + CHOICES[decision]
            + "\n"
        )
    profile = json.dumps(row["profile"], ensure_ascii=False)
    return PROMPT.format(
        profile=profile, history=history, target=description(row[kind])
    )


def scorer(weights, device, letters):
    tok = AutoTokenizer.from_pretrained(
        weights, local_files_only=True, padding_side="left"
    )
    model = (
        AutoModelForImageTextToText.from_pretrained(
            weights, local_files_only=True, dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    ids = [tok.encode(x, add_special_tokens=False) for x in letters]
    assert all(len(xs) == 1 for xs in ids)
    ids = [xs[0] for xs in ids]
    saved = {}

    @torch.inference_mode()
    def run(prompts):
        unique = list(dict.fromkeys(p for p in prompts if p not in saved))
        unique.sort(key=len)
        for i in range(0, len(unique), 4):
            batch = unique[i : i + 4]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=False,
                )
                for p in batch
            ]
            inputs = tok(
                texts, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(device)
            logits = (
                model(**inputs, use_cache=False, logits_to_keep=1)
                .logits[:, -1, ids]
                .float()
            )
            probs = logits.softmax(dim=-1).cpu().tolist()
            saved.update(zip(batch, probs, strict=True))
            if i % 40 == 0:
                print(i, len(unique), flush=True)
        return [saved[p] for p in prompts]

    return run


def main(weights, device):
    run = scorer(weights, device, "ABCD")
    packet = read(CACHE / "packet.jsonl")
    seed = run([make_prompt(r, "seed") for r in packet])
    write(
        ROOT / "qwen_seed.jsonl",
        [{"uid": r["uid"], "probs": p} for r, p in zip(packet, seed, strict=True)],
    )
    # Keys supply only the allowed demonstration choice and the wrong-person
    # control. The target and any other personal answers stay outside prompts.
    keys = read(CACHE / "key.jsonl")
    hist = {
        "none": [None] * len(keys),
        "real": [k["seed_y"] for k in keys],
        "auto": [max(range(4), key=lambda i: p[i]) for p in seed],
        "wrong": [keys[k["wrong_person"]]["seed_y"] for k in keys],
    }
    out = [{"uid": r["uid"]} for r in packet]
    for condition, items in hist.items():
        ps = run(
            [
                make_prompt(r, "target", item)
                for r, item in zip(packet, items, strict=True)
            ]
        )
        for row, p in zip(out, ps, strict=True):
            row[condition] = p
        write(ROOT / "qwen_target.jsonl", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    main(args.weights, args.device)
