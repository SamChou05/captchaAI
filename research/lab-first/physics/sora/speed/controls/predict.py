"""Frozen Qwen time-flow estimates from the shared 17-frame physics inputs."""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "controls"))
import prepare

ROOT = Path(
    os.getenv("SORA_SPEED_CONTROLS", str(prepare.MEDIA / "speed-controls"))
).resolve()
INFO = {
    "full": "The frames shown are uniformly sampled across the entire 5-second video.",
    "short": "The frames shown are uniformly sampled across only the first 1 second of a 5-second video.",
    "still": "Only the middle frame of a 5-second video is shown. Give your best estimate from this frame.",
}


def question(arm):
    return (
        INFO[arm]
        + " How does time pass in this video? A. Slow (slower than real time). B. Normal (real time). C. Fast (faster than real time). Reply with only the letter A, B or C."
    )


def infer(model, proc, uid, arm):
    import mlx.core as mx
    from PIL import Image

    with np.load(prepare.ROOT / "frames" / (uid + ".npz")) as frame:
        mode = "full" if arm == "still" else arm
        samples = frame[mode]
        record = json.loads(frame["info"].item())
    assert (
        samples.shape == (17, 160, 288, 3)
        and record["id"] == uid
        and record["duration"] == 5
        and record["fps"] == 30
    )
    kind = "image" if arm == "still" else "video"
    msg = [
        {
            "role": "user",
            "content": [{"type": kind}, {"type": "text", "text": question(arm)}],
        }
    ]
    prompt = proc.apply_chat_template(
        msg, enable_thinking=False, tokenize=False, add_generation_prompt=True
    )
    if kind == "image":
        inputs = proc(
            text=prompt, images=[Image.fromarray(samples[8])], return_tensors="mlx"
        )
        kw = {
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
        }
    else:
        metadata = [{"frames_indices": record["indices"][arm], "fps": record["fps"]}]
        inputs = proc(
            text=prompt, videos=[samples], video_metadata=metadata, return_tensors="mlx"
        )
        grid = inputs["video_grid_thw"]
        assert grid.tolist() == [[9, 10, 18]]
        kw = {"pixel_values": inputs["pixel_values_videos"], "video_grid_thw": grid}
    logits = (
        model(inputs["input_ids"], **kw, logits_to_keep=1)
        .logits[0, -1]
        .astype(mx.float32)
    )
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "ABC"]
    assert all(len(v) == 1 for v in ids)
    values = logits[mx.array([s[0] for s in ids])]
    return {
        "id": uid,
        "p": mx.softmax(values).tolist(),
        "valid_mass": mx.exp(mx.logsumexp(values) - mx.logsumexp(logits)).item(),
    }


def main(checkpoint):
    import mlx.core as mx
    from mlx_vlm import load

    ROOT.mkdir(parents=True, exist_ok=True)
    rows = prepare.manifest()
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(checkpoint)
    for arm in INFO:
        path = ROOT / f"qwen_{arm}.jsonl"
        done = set()
        if path.exists():
            done = {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        with path.open("a") as out:
            for row in rows:
                uid = row["id"]
                if uid in done:
                    continue
                result = infer(model, proc, uid, arm)
                print(json.dumps(result, allow_nan=False), file=out, flush=True)
                mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1])
