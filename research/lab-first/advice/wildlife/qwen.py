"""Visual estimate under the same four natural-language messages as the original trial."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image


def prompt(hint, aid, warning, simulate):
    if warning:
        message = "AI model deferred, but predicts " if aid else "AI model deferred."
    else:
        message = "AI model predicts " if aid else ""
    if aid:
        message += "animal present." if hint else "no animal present."
    context = (
        "People have practiced a camera trap task with 10 examples, on 9 of which the AI prediction was correct. "
        "Predict how an ordinary participant would answer the question after seeing the following image and any message. "
        if simulate
        else "Inspect this camera trap still closely, including the horizon and edges. Animals can be distant or only partly visible. "
    )
    return (
        context
        + "\nImage 1: "
        + message
        + "\nIs there an animal? Choose 1 definitely no animal, 2 probably no animal, 3 unsure, 4 probably animal present, 5 definitely animal present. Reply with just the number."
    )


def main(src):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(src)
    words = [
        proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 6)
    ]
    assert all(len(t) == 1 for t in words)
    ids = mx.array([x[0] for x in words])
    hints = np.load("data.npz")["hint"]
    keys = json.loads(Path("keys.json").read_text())
    target = Path("qwen.jsonl")
    done = (
        {tuple(r["info"]) for r in map(json.loads, target.read_text().splitlines())}
        if target.exists()
        else set()
    )
    with target.open("a") as f:
        for k, name in enumerate(keys):
            im = Image.open(Path("photos") / (name.split("/")[-1] + ".jpg")).convert(
                "RGB"
            )
            im.thumbnail((736, 552))
            for warn in (0, 1):
                for hint in (0, 1):
                    for sim in (0, 1):
                        info = (k, warn, hint, sim)
                        if info in done:
                            continue
                        q = prompt(hints[k], hint, warn, sim)
                        text = apply_chat_template(
                            proc, model.config, q, num_images=1, enable_thinking=False
                        )
                        scores = None
                        for v in stream_generate(
                            model,
                            proc,
                            text,
                            image=im,
                            max_tokens=1,
                            enable_thinking=False,
                        ):
                            if v.logprobs is not None:
                                scores = (
                                    v.logprobs.reshape(-1)[ids]
                                    .astype(mx.float32)
                                    .tolist()
                                )
                        assert scores is not None
                        print(
                            json.dumps(dict(info=info, scores=scores)),
                            file=f,
                            flush=True,
                        )


if __name__ == "__main__":
    main(sys.argv[1])
