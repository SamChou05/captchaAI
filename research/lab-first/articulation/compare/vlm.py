"""Score the original asset prompt and its rendered joint sweep with Qwen3.5."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

PREFIX = (
    "The image shows one generated 3D simulation asset from two camera angles (rows). "
    "In each row the frames proceed left to right from rest, through halfway, to the "
    "end of the modeled joint range. The asset was requested as follows. {prompt}\n"
)
QUESTIONS = {
    "rating": (
        "Rate its suitability for a curated dataset. Start at five points. Deduct one "
        "per minor flaw in geometry realism, presence of expected moving parts or "
        "physical plausibility of their articulation. Severe flaws such as floating "
        "parts or impossible motion deserve a score below four. Which score from "
        "1 to 5? Answer with one digit only."
    ),
    "motion": (
        "Does this object open or articulate correctly as described? Check which part "
        "moves, its axis, direction and range, and whether it stays attached without "
        "passing through the body. Answer Yes or No."
    ),
    "defect": (
        "Would you discard this generated asset? Discard it for a major structural "
        "or motion error, or at least two minor flaws in geometry or articulation. "
        "Does it meet that discard criterion? Answer Yes or No."
    ),
}


def score(model, proc, text, choices, image):
    ids = [proc.tokenizer.encode(x, add_special_tokens=False) for x in choices]
    assert all(len(k) == 1 for k in ids)
    tokens = mx.array([k[0] for k in ids])
    prompt = apply_chat_template(proc, model.config, text, num_images=1, enable_thinking=False)
    result = None
    for part in stream_generate(
        model, proc, prompt, image=[image], max_tokens=1, enable_thinking=False
    ):
        if part.logprobs is not None:
            result = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
    assert result is not None
    return result


def main(path):
    model, proc = load(path)
    out = Path("vlm.jsonl")
    done = (
        {r["id"] for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    )
    with out.open("a") as fp:
        for file in sorted(Path("records").glob("*/sweep.png")):
            folder = file.parent
            if folder.name in done:
                continue
            prompt = (folder / "prompt.txt").read_text().strip()
            text = PREFIX.format(prompt=prompt)
            result = {"id": folder.name}
            with Image.open(file) as image:
                for task, question in QUESTIONS.items():
                    choices = list("12345") if task == "rating" else ["Yes", "No"]
                    result[task] = score(model, proc, text + question, choices, image)
            print(json.dumps(result), file=fp, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
