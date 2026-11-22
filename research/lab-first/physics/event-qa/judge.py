"""Judge one clip on its endpoint and on the broader prompt."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load

from video import read


def main(weights):
    model, proc = load(weights)
    prefix = "v" if "--rules" in sys.argv else ""
    rows = json.loads(Path(prefix + "manifest.json").read_text())
    dest = Path(prefix + "qwen.jsonl")
    with dest.open("w") as f:
        for r in rows:
            path = str(Path(r["video"]).absolute().with_suffix(""))
            frames, meta = read(path, 12, (288, 192))
            hidden = None
            for kind, chars in [("event", "ABC"), ("adherence", "12345")]:
                tok = [
                    proc.tokenizer.encode(c, add_special_tokens=False) for c in chars
                ]
                assert all(len(t) == 1 for t in tok)
                select = mx.array([t[0] for t in tok])
                if kind == "event":
                    q = (
                        "Watch the video and answer based on what is visible. "
                        + r["question"]
                        + " Answer A for yes, B for no, or C if unclear. Reply with one letter only."
                    )
                    score = [1, 0, 0.5]
                else:
                    q = (
                        "Rate how well the video actually depicts the following scenario, including the objects, action and outcome. Scenario: "
                        + r["prompt"]
                        + " Give one digit from 1 (fails completely) to 5 (matches completely)."
                    )
                    score = [0, 0.25, 0.5, 0.75, 1]
                message = [
                    {
                        "role": "user",
                        "content": [{"type": "video"}, {"type": "text", "text": q}],
                    }
                ]
                prompt = proc.apply_chat_template(
                    message,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                inputs = proc(
                    text=prompt,
                    videos=[frames],
                    video_metadata=[meta],
                    return_tensors="mlx",
                )
                pix, grid = inputs["pixel_values_videos"], inputs["video_grid_thw"]
                assert grid.tolist() == [[6, 12, 18]]
                if hidden is None:
                    hidden = model.vision_tower(
                        pix.astype(model.vision_tower.patch_embed.proj.weight.dtype),
                        grid,
                    )[0]
                out = model(
                    inputs["input_ids"],
                    pixel_values=pix,
                    video_grid_thw=grid,
                    cached_image_features=hidden,
                    logits_to_keep=1,
                )
                raw = out.logits[0, -1, :].astype(mx.float32)[select]
                probs = mx.softmax(raw, axis=0).tolist()
                mean = sum(x * y for x, y in zip(probs, score))
                result = {"id": r["id"], "kind": kind, "score": mean, "probs": probs}
                print(json.dumps(result), file=f, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
