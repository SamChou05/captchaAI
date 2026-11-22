"""Suggest another erase region after observing a marked region."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, generate, load
from PIL import Image

from packet import ROOT, marker

prompt = """The small cyan ring indicates a location that a particular viewer wants a photo editor to remove or tone down. Based on the marked choice, suggest ONE different region that this SAME viewer may want removed as well. Preserve the main subject. The new region might be a similar object or a different distraction. Give your best point firmly inside another region, even if you think the viewer probably wants only one edit. Give confidence that a secondary edit is wanted, 0 = unlikely, 1 = maybe, 2 = likely. Report exactly [x,y,c] as integers, x from 0 at left to 1000 at right, y from 0 at top to 1000 at bottom, c from 0 to 2. Reply only with the array."""
box = (
    prompt[: prompt.index("Give your best point")]
    + "Give a tight bounding box around the additional region, even if you think the viewer probably wants only one edit. Coordinates 0 to 1000, x from left to right and y top to bottom. Reply only [xmin,ymin,xmax,ymax]."
)


def main(path, boxes=False):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(path)
    text = apply_chat_template(
        proc,
        model.config,
        box if boxes else prompt,
        num_images=1,
        enable_thinking=False,
    )
    dest = Path("model_boxes.jsonl" if boxes else "model.jsonl")
    done = (
        {r["id"] for r in map(json.loads, dest.read_text().splitlines())}
        if dest.exists()
        else set()
    )
    rows = [
        x for k in ["train", "test"] for x in json.loads(Path(k + ".json").read_text())
    ]
    tic = time.monotonic()
    with dest.open("a") as f:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            im = Image.open(ROOT / row["path"]).convert("RGB")
            im.thumbnail((560, 560))
            marker(im, row["cx"], row["cy"])
            result = generate(
                model,
                proc,
                prompt=text,
                image=im,
                max_tokens=45,
                temperature=0,
                verbose=False,
                enable_thinking=False,
            )
            print(json.dumps(dict(id=row["id"], text=result.text)), file=f, flush=True)
            if i % 32 == 0:
                print(i, round(time.monotonic() - tic), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--box" in sys.argv)
