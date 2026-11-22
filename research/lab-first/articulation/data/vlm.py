"""Frozen VLM choice from three frames of each candidate, including order reversal."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate

QUESTION = (
    "You see two possible motions A and B for the same blue door. Each column "
    "shows the door closed, partly open, then open. Which animation shows the blue "
    "door opening around its intended hinge? Choose the more plausible motion, "
    "using visible cues such as handles and nearby parts. Answer with A or B only."
)


def main(path):
    model, proc = load(path)
    toks = [proc.tokenizer.encode(k, add_special_tokens=False) for k in "AB"]
    assert all(len(t) == 1 for t in toks)
    ids = mx.array([t[0] for t in toks])
    prompt = apply_chat_template(proc, model.config, QUESTION, num_images=1, enable_thinking=False)
    dest = Path("qwen.jsonl")
    done = {x["id"] for x in map(json.loads, dest.open())} if dest.exists() else set()
    with dest.open("a") as f:
        for pic in sorted(Path("packet/public").glob("*.png")):
            if pic.stem in done:
                continue
            probs = []
            for img in [pic, Path(".work/swapped") / pic.name]:
                for part in stream_generate(
                    model, proc, prompt, image=[str(img)], max_tokens=1, enable_thinking=False
                ):
                    if part.logprobs is None:
                        continue
                    lp = part.logprobs.reshape(-1)[ids].astype(mx.float32)
                    probs.append(mx.softmax(lp, axis=-1).tolist()[0])
                    break
            assert len(probs) == 2
            avg = 0.5 * (probs[0] + 1 - probs[1])
            f.write(json.dumps(dict(id=pic.stem, prob_a=avg, raw_a=probs), allow_nan=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1])
