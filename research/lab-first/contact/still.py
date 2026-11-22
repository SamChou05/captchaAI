"""Image-only pre-contact inputs. Model estimates a single point before seeing a grasp."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from fetch import CACHE, ROOT, events, images, manifest, path


def prepare():
    records = []
    for r in events():
        m = manifest(r["id"])
        box = m["anchors"][str(m["observation"])].get("contact_obj_bbox")
        if not box:
            continue
        norm = np.array(box["coords"]).reshape(4, 2) / [m["width"], m["height"]]
        with Image.open(path(images(m)[0])) as f:
            size = np.array(f.size)
            points = norm * size
            center = points.mean(0)
            radius = max(np.ptp(points, axis=0).max() * 0.7, 30)
            lo = np.maximum(np.floor(center - radius), 0).astype(int)
            hi = np.minimum(np.ceil(center + radius), size).astype(int)
            sub = f.crop((*lo, *hi)).convert("RGB")
            out = CACHE / "crop" / (r["id"] + ".png")
            out.parent.mkdir(exist_ok=True)
            sub.save(out)
        records.append(
            {
                **r,
                "action": m["action"],
                "lo": (lo / size).tolist(),
                "hi": (hi / size).tolist(),
                "size": size.tolist(),
            }
        )
    (CACHE / "still.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def items():
    return [json.loads(l) for l in (CACHE / "still.jsonl").read_text().splitlines()]


def crop(r):
    with Image.open(CACHE / "crop" / (r["id"] + ".png")) as f:
        return f.convert("RGB")


def qwen(weights):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, proc = load(str(weights))
    out = ROOT / "qwen.jsonl"
    done = (
        {json.loads(r)["id"] for r in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    with out.open("a") as f:
        for r in items():
            if r["id"] in done:
                continue
            img = crop(r).resize((336, 336), Image.Resampling.LANCZOS)
            task = (
                f"The person is about to {r['action']}. Predict the point on the {r['object']} where their thumb will make contact. "
                "Return just one point [x, y] with x and y normalized from 0 to 1000 relative to this image. Origin at top left."
            )
            prompt = apply_chat_template(
                proc, model.config, task, num_images=1, enable_thinking=False
            )
            text = generate(
                model,
                proc,
                prompt,
                image=[img],
                max_tokens=40,
                temperature=0,
                verbose=False,
            ).text
            match = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text)
            xy = (
                np.array([float(v) for v in match.groups()]) / 1000
                if match
                else np.array([0.5, 0.5])
            )
            full = r["lo"] + xy * (np.array(r["hi"]) - r["lo"])
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "text": text,
                        "parsed": bool(match),
                        "point": full.tolist(),
                    }
                )
                + "\n"
            )
            f.flush()
            done.add(r["id"])
            if len(done) % 10 == 0:
                print(len(done), flush=True)


def dino(weights):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(weights, local_files_only=True).eval()
    torch.set_num_threads(3)
    rows = items()
    output = []
    with torch.inference_mode():
        for i in range(0, len(rows), 8):
            batch = []
            for r in rows[i : i + 8]:
                p = (
                    np.array(crop(r).resize((196, 196), Image.Resampling.BILINEAR))
                    / 255.0
                )
                batch.append(
                    ((p - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(
                        2, 0, 1
                    )
                )
            y = model(
                pixel_values=torch.from_numpy(np.array(batch, dtype=np.float32))
            ).last_hidden_state
            output.extend(y.numpy().astype(np.float16))
    np.savez_compressed(
        CACHE / "features.npz", x=np.stack(output), ids=[r["id"] for r in rows]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qwen", type=Path)
    p.add_argument("--dino", type=Path)
    a = p.parse_args()
    if a.qwen:
        qwen(a.qwen)
    elif a.dino:
        dino(a.dino)
    else:
        prepare()
