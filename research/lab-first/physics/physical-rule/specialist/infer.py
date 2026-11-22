"""Compute VideoPhy-2 rule and PC probabilities on local videos."""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import LlamaTokenizer

from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.processing_mplug_owl import (
    MplugOwlImageProcessor,
    MplugOwlProcessor,
)
from template import PROMPT_PHYSICS, PROMPT_RULE

WORDS = ["zero", "one", "two", "three", "four", "five"]


def cohort(data):
    rows = [
        json.loads(s) for s in (data / "blind_manifest.jsonl").read_text().splitlines()
    ]
    return sorted(rows, key=lambda row: row["split"] != "test")


def processor(weights):
    tokenizer = LlamaTokenizer.from_pretrained(weights)
    return MplugOwlProcessor(MplugOwlImageProcessor.from_pretrained(weights), tokenizer)


def features(model, pixels):
    hidden = model.vision_model(pixels, return_dict=True).last_hidden_state
    mask = torch.ones(
        hidden.size()[:-1], dtype=torch.long, device=pixels.device
    ).flatten(1, 2)
    return model.abstractor(
        query_embeds=model.query_tokens,
        temporal_query_embeds=model.temporal_query_tokens,
        encoder_hidden_states=hidden,
        encoder_attention_mask=mask,
        return_dict=True,
    ).last_hidden_state


def answer_tokens(tokenizer):
    vocab = tokenizer.get_vocab()
    return [
        [
            tok
            for text, tok in vocab.items()
            if text.lstrip("▁").lower() in (word, str(i))
        ]
        for i, word in enumerate(WORDS)
    ]


def distribution(logits, groups, allowed):
    scores = logits.float().softmax(-1)
    probs = torch.stack([scores[groups[k]].sum() for k in allowed])
    mass = probs.sum().item()
    assert mass > 0
    return (probs / mass).tolist(), mass


@torch.inference_mode()
def predict(model, proc, rule, visual, groups):
    inputs = proc(
        text=[PROMPT_RULE.format(rule=rule), PROMPT_PHYSICS], return_tensors="pt"
    )
    ids = inputs["input_ids"]
    att = inputs["attention_mask"]
    prefixes = [[], []]
    # Match the authors’ media-token splice and follow greedy whitespace.
    for _ in range(4):
        emb = model.get_input_embeddings()(ids.clamp_min(0).to(model.device))
        for i, line in enumerate(ids):
            pos = torch.nonzero(line < 0).flatten()
            assert len(pos) == 65 and int(pos[-1] - pos[0]) == 64
            emb[i, int(pos[0]) : int(pos[0]) + 65] = visual[0]
        out = model(
            inputs_embeds=emb,
            attention_mask=att.to(device=model.device, dtype=torch.bfloat16),
            use_cache=False,
        ).logits
        last = att.sum(1).long() - 1
        logits = torch.stack([out[j, int(p)] for j, p in enumerate(last)]).cpu()
        top = logits.argmax(-1).tolist()
        blanks = [
            proc.tokenizer.convert_ids_to_tokens(tok) in ("▁", "<0x0A>") for tok in top
        ]
        if not any(blanks):
            break
        ids = torch.nn.functional.pad(ids, (0, 1))
        att = torch.nn.functional.pad(att, (0, 1))
        for i, blank in enumerate(blanks):
            if blank:
                ids[i, last[i] + 1] = top[i]
                att[i, last[i] + 1] = 1
                prefixes[i].append(top[i])
    else:
        raise ValueError("No answer token after four generation steps")
    rule_probs, rule_mass = distribution(logits[0], groups, [0, 1, 2])
    pc_probs, pc_mass = distribution(logits[1], groups, [1, 2, 3, 4, 5])
    return {
        "p_yes": rule_probs[1],
        "p_no": rule_probs[0],
        "p_unknown": rule_probs[2],
        "pc_probs": pc_probs,
        "pc_mean": sum(i * p for i, p in enumerate(pc_probs, 1)),
        "pc_mode": pc_probs.index(max(pc_probs)) + 1,
        "rule_mass": rule_mass,
        "pc_mass": pc_mass,
        "tokens": top,
        "prefixes": prefixes,
    }


def load(weights):
    return MplugOwlForConditionalGeneration.from_pretrained(
        weights, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval()


@torch.inference_mode()
def main(weights, data):
    proc = processor(weights)
    model = load(weights).to("mps")
    groups = answer_tokens(proc.tokenizer)
    path = Path("predictions.jsonl")
    done = (
        {json.loads(line)["id"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    start = time.monotonic()
    with path.open("a") as target:
        for i, row in enumerate(cohort(data), 1):
            if row["id"] in done:
                continue
            pixels = proc(
                videos=[str(data / row["path"])], num_frames=32, return_tensors="pt"
            )
            visual = features(model, pixels.to(device="mps", dtype=torch.bfloat16))
            rec = predict(model.language_model, proc, row["rule"], visual, groups)
            rec.update(id=row["id"], split=row["split"])
            print(json.dumps(rec, allow_nan=False), file=target, flush=True)
            if i <= 3 or i % 20 == 0:
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
