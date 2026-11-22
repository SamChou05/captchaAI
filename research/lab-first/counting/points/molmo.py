"""Record frozen spatial predictions, optionally on partially marked images."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.models.molmo_point.point_utils import extract_points_from_text
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image, ImageDraw

from replay import layout

WORK = Path(".work")


def cases(mode):
    for n in ["pascal"] if mode == "pascal" else ["pixmo", "penguins"]:
        for r in json.loads((WORK / (n + ".json")).read_text()):
            base = "Point to the " + r["label"] + "."
            if mode == "pascal":
                yield r["id"], "Point to the center of one " + r["label"] + ".", [], None
            if mode == "original":
                yield r["id"], base, [], None
            if mode == "known":
                k = len(r["ref"])
                if k > 1:
                    q = f"There are {k} instances of {r['label']}. Point to all {k}."
                    yield r["id"], q, [], None
            if mode == "marked" and len(r["ref"]) >= 2:
                for m in (0, 1, 2):
                    q = f"Point to all {r['label']} without a magenta dot. If there are none, say none."
                    missing, visible = layout(r, m)
                    yield r["id"], q, [r["ref"][j] for j in visible], missing


def draw_anchors(im, anchors):
    pen = ImageDraw.Draw(im)
    rad = max(3, round(max(im.size) * 0.012))
    for x, y in anchors:
        pen.ellipse(
            (x - rad, y - rad, x + rad, y + rad), fill="#ff00ff", outline="white", width=max(1, rad // 5)
        )


def main(model_dir):
    mode = "original"
    model, proc = load(model_dir)
    model.set_dtype(mx.bfloat16)
    proc.image_processor.max_crops = 4
    path = Path("molmo_" + mode + ".jsonl")

    def key(rec):
        return rec["id"], tuple(rec["missing"] or [])

    done = {key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    start = time.monotonic()
    with path.open("a") as writer:
        for uid, prompt, anchors, missing in cases(mode):
            rec = dict(id=uid, missing=missing)
            if key(rec) in done:
                continue
            im = Image.open(WORK / "imgs" / f"{uid}.png").convert("RGB")
            width, height = im.size
            im.thumbnail((640, 640), Image.Resampling.LANCZOS)
            formatted = apply_chat_template(proc, model.config, prompt, num_images=1)
            raw = generate(
                model, proc, formatted, image=[im], max_tokens=100, temperature=0.0, verbose=False
            ).text
            xy = extract_points_from_text(raw, proc._pointing_metadata)
            rec["raw"] = raw
            rec["xy"] = [[p[2] * width / im.width, p[3] * height / im.height] for p in xy]
            done.add(key(rec))
            writer.write(json.dumps(rec) + "\n")
            writer.flush()
            if len(done) % 10 == 1:
                print(len(done), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
