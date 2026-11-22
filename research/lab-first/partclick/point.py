"""Predict a single point with the shared MolmoPoint-8B batcher."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.molmo_point.point_utils import extract_points_from_text
from model import advance, prefill, setup, text
from PIL import Image


def batch(tasks, model, proc, meta):
    kv, first, _ = prefill(model, proc, tasks, Path("."))
    err = mx.full((len(tasks),), -1, dtype=mx.int32)
    state = {
        "token": first.astype(mx.int32),
        "patch": err,
        "sub": err,
        "cache": model._image_cache,
        "kv": kv,
        "work": [{"id": r["id"], "seq": []} for r in tasks],
    }
    results, _ = advance(model, proc, state, kv[0].offset + 20, final=True)
    for answer in results:
        tokens = "".join(
            "".join(f"<POINT_{z}>" for z in seq) + str(i + 1)
            for i, seq in enumerate(answer["points"])
            if len(seq) == 3
        )
        xy = extract_points_from_text(tokens, meta)
        yield {
            "id": answer["id"],
            "xy": [[x, y] for _, _, x, y in xy],
            "text": answer["text"],
        }


def main():
    model, proc = setup(sys.argv[1])
    proc(
        text=[text(model, proc, "Point to the object.")],
        images=[Image.new("RGB", (378, 378))],
    )
    meta = proc._pointing_metadata
    items = json.loads(Path("manifest.json").read_text())
    for prompt, question in [
        ("spout", "Point to the tip of the spout."),
        ("lid", "Point to the center of the lid."),
    ]:
        path = Path(prompt + ".jsonl")
        done = (
            {r["id"] for r in map(json.loads, path.open())} if path.exists() else set()
        )
        jobs = [
            {"id": r["id"], "question": question, "image_path": f"images/{r['id']}.png"}
            for r in items
            if r["id"] not in done and (prompt == "spout" or r["category"] == "mesh")
        ]
        with path.open("a") as f:
            for i in range(0, len(jobs), 8):
                for r in batch(jobs[i : i + 8], model, proc, meta):
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(prompt, i, flush=True)


if __name__ == "__main__":
    main()
