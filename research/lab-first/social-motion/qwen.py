"""Predict the original three-way relationship with Qwen3.5."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load

from view import frames

TEXT = """Two creatures with eyes move around in a simple environment. They can move over colored landmarks but cannot pass through walls. They can carry or push objects. Based on the motion, how would you describe their relationship? A. Friendly or cooperative. B. Neutral. C. Adversarial or competitive. Answer only A, B, or C."""


def main(weights):
    model, proc = load(weights)
    labels = mx.array(
        [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "ABC"]
    )
    message = [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": TEXT}]}
    ]
    prompt = proc.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    items = json.loads(Path("items.json").read_text())
    binary = "--binary" in sys.argv
    dest = Path("qwen_binary.jsonl" if binary else "qwen.jsonl")
    done = (
        {(v["id"], v["kind"]) for v in map(json.loads, dest.read_text().splitlines())}
        if dest.exists()
        else set()
    )
    with dest.open("a") as f:
        for r in sorted(items, key=lambda x: x["split"]):
            kinds = ["clip", "prefix"] if r["split"] == "test" else ["clip"]
            if binary:
                if r["split"] != "test":
                    continue
                kinds = ["ab", "ba"]
            for kind in kinds:
                uid = r["id"]
                if (uid, kind) in done:
                    continue
                n = min(r["frames_used"], 50) if kind == "prefix" else r["frames_used"]
                if binary:
                    a, b = ("A", "B") if kind == "ab" else ("B", "A")
                    message[0]["content"][1]["text"] = (
                        "Watch the two triangles with eyes moving around the walls. They can carry colored balls. "
                        "Do they seem to be working together toward a shared goal, or acting independently? "
                        f"Answer {a} for working together or {b} for acting independently. Reply with one letter only."
                    )
                    prompt = proc.apply_chat_template(
                        message,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                images, meta = frames(uid, n, 16, (256, 256))
                inp = proc(
                    text=prompt,
                    videos=[images],
                    video_metadata=[meta],
                    return_tensors="mlx",
                )
                pix, grid = inp["pixel_values_videos"], inp["video_grid_thw"]
                assert grid.tolist() == [[8, 16, 16]]
                hidden = model.vision_tower(
                    pix.astype(model.vision_tower.patch_embed.proj.weight.dtype), grid
                )[0]
                out = model(
                    inp["input_ids"],
                    pixel_values=pix,
                    video_grid_thw=grid,
                    cached_image_features=hidden,
                    logits_to_keep=1,
                )
                logits = out.logits[0, -1, :].astype(mx.float32)[labels]
                print(
                    json.dumps(
                        {
                            "id": uid,
                            "kind": kind,
                            "probs": mx.softmax(logits, axis=0).tolist(),
                        }
                    ),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    main(sys.argv[1])
