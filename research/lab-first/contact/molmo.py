"""Use the specialist MolmoPoint to predict contact on a target-centered crop."""

import json

import numpy as np
from mlx_vlm import generate, load
from mlx_vlm.models.molmo_point.point_utils import extract_points_from_text
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image

from still import CACHE, ROOT, crop, items


def run():
    model, proc = load(str(CACHE / "molmo"))
    file = ROOT / "molmo.jsonl"
    done = (
        {json.loads(s)["id"] for s in file.read_text().splitlines()}
        if file.exists()
        else set()
    )
    with file.open("a") as out:
        for r in items():
            if r["id"] in done:
                continue
            image = crop(r).resize((336, 336), Image.Resampling.LANCZOS)
            task = f"Point to the spot on the {r['object']} where a person's thumb should touch to {r['action']}."
            prompt = apply_chat_template(proc, model.config, task, num_images=1)
            result = generate(
                model,
                proc,
                prompt,
                image=[image],
                max_tokens=55,
                temperature=0.0,
                verbose=False,
            )
            raw = result.text
            if len(done) < 3:
                print(raw, flush=True)
            points = extract_points_from_text(raw, proc._pointing_metadata)
            xy = np.array(points[0][2:]) / 336 if points else np.array([0.5, 0.5])
            full = r["lo"] + xy * (np.array(r["hi"]) - r["lo"])
            out.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "text": raw,
                        "parsed": bool(points),
                        "point": full.tolist(),
                    }
                )
                + "\n"
            )
            out.flush()
            done.add(r["id"])
            if len(done) % 10 == 0:
                print(len(done), flush=True)


if __name__ == "__main__":
    run()
