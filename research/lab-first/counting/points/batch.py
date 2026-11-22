"""One-tile inference using the sibling study's validated MolmoPoint batcher."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import generate
from mlx_vlm.models.molmo_point.point_utils import extract_points_from_text
from model import advance, prefill, setup, text
from PIL import Image

from molmo import WORK, cases, draw_anchors


def long_prompt(model, proc, item, steps):
    with Image.open(item["image_path"]) as source:
        w, h = source.size
        im = source.convert("RGB").resize((378, 378), Image.Resampling.LANCZOS)
    prompt = text(model, proc, item["question"])
    raw = generate(model, proc, prompt, image=[im], max_tokens=steps, temperature=0.0, verbose=False).text
    xy = extract_points_from_text(raw, proc._pointing_metadata)
    return dict(id=item["id"], xy=[[x * w / 378, y * h / 378] for _, _, x, y in xy], text=raw, stock=True)


def main(model_dir, mode):
    model, proc = setup(model_dir)
    out = Path("molmo_" + mode + ".jsonl")
    done = {r["id"] for r in map(json.loads, out.open())} if out.exists() else set()
    groups = defaultdict(list)
    counters = Counter()
    (WORK / "marked").mkdir(exist_ok=True)
    for uid, question, anchors, missing in cases(mode):
        path = WORK / "imgs" / (uid + ".png")
        if mode == "marked":
            if not uid.startswith("pix"):
                site = uid[:5]
                if not missing:
                    counters[site] += 1
                if counters[site] > 2:
                    continue
            with Image.open(path) as im:
                img = im.copy()
            draw_anchors(img, anchors)
            uid += "_" + str(len(missing))
            path = WORK / "marked" / (uid + ".png")
            img.save(path, compress_level=1)
        if uid in done:
            continue
        key = len(proc.tokenizer.encode(text(model, proc, question)))
        groups[key].append(dict(id=uid, question=question, image_path=str(path)))
    # All batches use the same one-tile patch mapping.
    proc(text=[text(model, proc, "Point to the object.")], images=[Image.new("RGB", (378, 378))])
    meta = proc._pointing_metadata
    with out.open("a") as writer:
        for group in groups.values():
            for i in range(0, len(group), 12):
                tasks = group[i : i + 12]
                # The companion count batcher assumes an expanded prompt <448 tokens.
                steps = 16 if mode == "pascal" else 84
                pilot = proc(
                    text=[text(model, proc, tasks[0]["question"])], images=[Image.new("RGB", (378, 378))]
                )
                if pilot["input_ids"].shape[1] >= 448:
                    for item in tasks:
                        writer.write(json.dumps(long_prompt(model, proc, item, steps)) + "\n")
                        writer.flush()
                    continue
                kv, first, _ = prefill(model, proc, tasks, Path("."))
                blank = mx.full((len(tasks),), -1, dtype=mx.int32)
                state = dict(
                    token=first.astype(mx.int32),
                    patch=blank,
                    sub=blank,
                    cache=model._image_cache,
                    kv=kv,
                    work=[dict(id=r["id"], seq=[]) for r in tasks],
                )
                results, _ = advance(model, proc, state, state["kv"][0].offset + steps, final=True)
                for item, answer in zip(tasks, results, strict=True):
                    assert item["id"] == answer["id"]
                    parts = []
                    for j, ids in enumerate(answer["points"]):
                        if len(ids) == 3:
                            parts.append("".join(f"<POINT_{z}>" for z in ids) + str(j + 1))
                    xy = extract_points_from_text("".join(parts), meta)
                    with Image.open(item["image_path"]) as im:
                        loc = [[x * im.width / 378, y * im.height / 378] for _, _, x, y in xy]
                    result = dict(id=item["id"], xy=loc)
                    if mode != "pascal":
                        result.update(end=answer["end"], text=answer["text"])
                    writer.write(json.dumps(result) + "\n")
                writer.flush()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
