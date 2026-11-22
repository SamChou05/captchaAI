"""Rate a video on the requested five-point scale with frozen Qwen3.5-9B."""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import OPTIONS, QUESTION, ROOT, manifest


def predict(model, proc, uid, arm):
    with np.load(ROOT / "frames" / (uid + ".npz")) as f:
        video = f[arm]
        meta = json.loads(f["info"].item())
    assert video.shape == (17, 160, 288, 3)
    prompt = QUESTION + " " + OPTIONS + " Reply with only the number."
    messages = [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": prompt}],
        }
    ]
    text = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    pixels = proc(
        text=text,
        videos=[video],
        video_metadata=[{"frames_indices": meta["indices"][arm], "fps": meta["fps"]}],
        return_tensors="mlx",
    )
    x = pixels["input_ids"]
    grid = pixels["video_grid_thw"]
    assert grid.tolist() == [[9, 10, 18]], grid.tolist()
    logits = (
        model(
            x,
            pixel_values=pixels["pixel_values_videos"],
            video_grid_thw=grid,
            logits_to_keep=1,
        )
        .logits[0, -1]
        .astype(mx.float32)
    )
    items = [proc.tokenizer.encode(s, add_special_tokens=False) for s in "12345"]
    assert all(len(v) == 1 for v in items)
    subset = logits[mx.array([s[0] for s in items])]
    p = mx.softmax(subset).tolist()
    return {
        "id": uid,
        "p": p,
        "score": sum(i * v for i, v in enumerate(p, 1)),
        "choice": int(np.argmax(p) + 1),
        "valid_digit_mass": float(
            mx.exp(mx.logsumexp(subset) - mx.logsumexp(logits)).item()
        ),
        "tokens": x.shape[-1],
    }


def main(weights, arms):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(weights)
    ids = [r["id"] for r in manifest()]
    for arm in arms:
        out = ROOT / f"qwen_{arm}.jsonl"
        done = (
            {json.loads(s)["id"] for s in out.read_text().splitlines()}
            if out.exists()
            else set()
        )
        with out.open("a") as f:
            for uid in ids:
                if uid in done:
                    continue
                pred = predict(model, proc, uid, arm)
                print(json.dumps(pred, allow_nan=False), file=f, flush=True)
                mx.clear_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("conditions", nargs="+", choices=["full", "short"])
    args = parser.parse_args()
    main(args.weights, args.conditions)
