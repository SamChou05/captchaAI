"""Score event questions on uniformly sampled clips with a local video-language model."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate


def run(model_path):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(model_path)
    ids = mx.array(
        [proc.tokenizer.encode(t, add_special_tokens=False)[0] for t in "YN"]
    )
    path = Path("qwen.jsonl")
    done = {v["id"] for v in map(json.loads, path.open())} if path.exists() else set()
    with path.open("a") as out:
        for case in json.loads(Path("outcome.json").read_text()):
            question = (
                case["question"]
                + " Answer according to the actual video. Reply with only Y for yes or N for no."
            )
            for uid in case["ids"]:
                if uid in done:
                    continue
                video = f"small/{uid}.mp4"
                kwargs = {
                    "video": video,
                    "enable_thinking": False,
                    "fps": 4,
                    "max_pixels": 55000,
                }
                text = apply_chat_template(proc, model.config, question, **kwargs)
                reply = None
                for part in stream_generate(model, proc, text, max_tokens=1, **kwargs):
                    if part.logprobs is None:
                        continue
                    z = part.logprobs.reshape(-1)[ids].astype(mx.float32)
                    reply = {
                        "id": uid,
                        "p_yes": float(mx.softmax(z)[0].item()),
                        "mass": float(mx.exp(z).sum().item()),
                        "tokens": int(part.prompt_tokens),
                    }
                assert reply is not None
                print(json.dumps(reply), file=out, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
