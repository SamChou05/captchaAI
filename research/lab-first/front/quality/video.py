"""Native four-way Qwen video judge, all letter positions counterbalanced."""

import json
import sys
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from mlx_vlm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import ROOT, selected

SIDE = 160
LETTERS = "ABCD"


def clip(path):
    out = []
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        for i in range(217):
            assert cap.grab()
            if not i % 24:
                ok, frame = cap.retrieve()
                assert ok
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                out.append(cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return np.array(out)


def question():
    content = []
    for name in ["Reference photo (stationary)", *LETTERS]:
        content.extend([{"type": "text", "text": name + ":"}, {"type": "video"}])
    content.append(
        {
            "type": "text",
            "text": "Which video reflects the shape of the object in the photo? Compare only the shape shown in the four rotating grey renders. Answer with the letter A, B, C or D.",
        }
    )
    return [{"role": "user", "content": content}]


def main(path):
    m, proc = load(path)
    prompt = proc.apply_chat_template(
        question(), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    codes = mx.array(
        [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    )
    output = ROOT / "video.jsonl"
    done = (
        {json.loads(v)["id"] for v in output.read_text().splitlines()}
        if output.exists()
        else set()
    )
    with output.open("a") as fp:
        for key in selected():
            if key in done:
                continue
            photo = cv2.imread(str(ROOT / "inputs" / (key + ".png")))
            photo = cv2.resize(photo, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
            ref = np.repeat(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)[None], 2, axis=0)
            clips = [clip(ROOT / "videos" / f"{key}_{i}.mp4") for i in range(4)]
            inputs = proc(
                text=prompt, videos=[ref, *clips], fps=1.0, return_tensors="mlx"
            )
            ids = inputs["input_ids"]
            pix, grid = inputs["pixel_values_videos"], inputs["video_grid_thw"]
            assert grid.tolist() == [[1, 10, 10]] + [[5, 10, 10]] * 4, grid.tolist()
            vis = m.vision_tower(
                pix.astype(m.vision_tower.patch_embed.proj.weight.dtype), grid
            )[0]
            fixed = vis[:25]
            features = mx.split(vis[25:], 4, axis=0)
            values = []
            for shift in range(4):
                order = np.roll(np.arange(4), shift)
                cache = mx.concatenate([fixed, *[features[i] for i in order]])
                logits = (
                    m(
                        ids,
                        pixel_values=pix,
                        video_grid_thw=grid,
                        cached_image_features=cache,
                        logits_to_keep=1,
                    )
                    .logits[0, -1, :]
                    .astype(mx.float32)
                )
                scores = np.array((logits[codes] - mx.logsumexp(logits)).tolist())
                values.append(scores[np.argsort(order)].tolist())
            print(json.dumps({"id": key, "values": values}), file=fp, flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1])
