import json
import os
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate

mx.set_cache_limit(512 * 1024 * 1024)
model, proc = load(os.environ.get("RANKING_QWEN", "/private/tmp/lab-first/video/qwen"))
question = (
    "The left video shows robot attempt A and the right video shows attempt B. "
    "The goal is to put the red can into the bin on the right of its own scene. "
    "Which segment helped achieve the goal more? Give priority to grasping the can. "
    "When close on grasping, compare how far the can moved. Treat equally good attempts as tied. "
    "Answer A for the left video, B for the right video, or T for a tie. Respond with only that letter."
)
ids = mx.array([proc.tokenizer.encode(t, add_special_tokens=False)[0] for t in "ABT"])
path = Path("qwen_video.jsonl")
done = {v["id"] for v in map(json.loads, path.open())} if path.exists() else set()
with path.open("a") as out:
    for file in sorted(Path("movies").glob("*.mp4")):
        uid = file.stem
        video = str(file)
        if uid in done:
            continue
        p = apply_chat_template(
            proc,
            model.config,
            question,
            video=video,
            enable_thinking=False,
            fps=20 / 3,
            max_pixels=55000,
        )
        for part in stream_generate(
            model,
            proc,
            p,
            video=video,
            max_tokens=1,
            enable_thinking=False,
            fps=20 / 3,
            max_pixels=55000,
        ):
            if part.logprobs is None:
                continue
            z = part.logprobs.reshape(-1)[ids].astype(mx.float32)
            r = {
                "id": uid,
                "scores": mx.softmax(z).tolist(),
                "mass": float(mx.exp(z).sum().item()),
                "tokens": int(part.prompt_tokens),
            }
        assert r["id"] == uid
        print(json.dumps(r), file=out, flush=True)
