"""Score marked screenshots with a frozen local Qwen3.5-9B (4-bit MLX). No feedback at inference."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL = Path("/private/tmp/lab-first/video/qwen")
PROMPT = (
    "Look at this mobile app screenshot. The magenta outline marks the element to judge. "
    "Does this element look tappable? Respond with exactly Yes or No."
)


class Judge:
    def __init__(self, weights, prompt):
        import mlx.core as mx
        from mlx_vlm import apply_chat_template, load

        self.model, self.processor = load(str(weights))
        self.text = apply_chat_template(
            self.processor,
            self.model.config,
            prompt,
            num_images=1,
            enable_thinking=False,
        )
        ids = [
            self.processor.tokenizer.encode(s, add_special_tokens=False)
            for s in ("Yes", "No")
        ]
        assert all(len(t) == 1 for t in ids), ids
        self.tokens = mx.array([t[0] for t in ids])

    def score(self, images):
        import mlx.core as mx

        feed = self.processor(
            text=[self.text] * len(images), images=images, return_tensors="np"
        )
        ids = mx.array(feed["input_ids"])
        inputs = self.model.get_input_embeddings(
            ids,
            pixel_values=mx.array(feed["pixel_values"]),
            image_grid_thw=mx.array(feed["image_grid_thw"]),
        )
        output = self.model.language_model(
            ids,
            inputs_embeds=inputs.inputs_embeds,
            position_ids=inputs.position_ids,
            return_hidden=True,
            logits_to_keep=1,
        )
        h = output.hidden_states[-1][:, -1, :].astype(mx.float32)
        logits = output.logits[:, -1, :].astype(mx.float32)
        selected = logits[:, self.tokens]
        mass = mx.softmax(logits, axis=-1)[:, self.tokens].sum(-1)
        features = (h / mx.linalg.norm(h, axis=-1, keepdims=True)).astype(mx.float16)
        mx.eval(selected, mass, features)
        result = [np.array(x) for x in (selected, mass, features)]
        assert all(np.isfinite(x).all() for x in result)
        return result


def export(cache, ids):
    keys, features = [], []
    output = []
    for row in ids:
        k = row["key"]
        path = cache / (k + ".npz")
        if not path.is_file():
            continue
        with np.load(path) as f:
            assert row["sha256"] == str(f["sha256"])
            assert PROMPT == str(f["prompt"])
            yes, no = f["logits"].astype(float)
            logodds = yes - no
            output.append(
                {
                    "key": k,
                    "img_id": row["img_id"],
                    "object_id": row["object_id"],
                    "qwen_logit": logodds,
                    "qwen_p": float(1 / (1 + np.exp(-logodds))),
                    "mass": float(f["mass"]),
                }
            )
            keys.append(k)
            features.append(f["features"])
    if keys:
        np.savez_compressed(
            ROOT / ".features.npz", keys=keys, features=np.stack(features)
        )
        (ROOT / ".features.npz").replace(ROOT / "features.npz")
        with (ROOT / ".scores").open("w") as f:
            for row in output:
                f.write(json.dumps(row) + "\n")
        (ROOT / ".scores").replace(ROOT / "qwen.jsonl")
        print(f"Exported {len(keys)} judgments.", flush=True)


def main(args):
    cache = ROOT / "cache" / "judgments"
    cache.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.index.read_text().splitlines()]
    if args.export_only:
        return export(cache, rows)
    pending = [r for r in rows if not (cache / (r["key"] + ".npz")).is_file()]
    if pending:
        judge = Judge(args.weights, PROMPT)
        start = time.monotonic()
        for pos in range(0, len(pending), args.batch_size):
            batch = pending[pos : pos + args.batch_size]
            images = []
            for row in batch:
                path = ROOT / row["path"]
                assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            results = judge.score(images)
            for row, logits, mass, features in zip(batch, *results, strict=True):
                path = cache / (row["key"] + ".npz")
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    sha256=row["sha256"],
                    prompt=PROMPT,
                    features=features,
                    mass=mass,
                    logits=logits,
                )
                tmp.replace(path)
            if (pos // args.batch_size) % 15 == 0:
                print(
                    pos + len(batch),
                    len(pending),
                    round(time.monotonic() - start),
                    flush=True,
                )
    export(cache, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=MODEL)
    p.add_argument("--index", type=Path, default=ROOT / "index.jsonl")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--export-only", action="store_true")
    main(p.parse_args())
