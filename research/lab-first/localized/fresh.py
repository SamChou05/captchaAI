"""Extract a prompt-disjoint fresh test of aggregated crowd taps on new images."""

import csv, hashlib, io
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DATA = ROOT / "data"
FRESH = WORK / "fresh"


def digest(s):
    return hashlib.sha256(("localized-v1|" + s).encode()).hexdigest()


def main():
    for folder in ("images", "inputs", "maps"):
        (FRESH / folder).mkdir(exist_ok=True, parents=True)
    reserved = {r["prompt_hash"] for r in csv.DictReader(open(DATA / "items.csv"))}
    seen = {r["pixels_sha256"] for r in csv.DictReader(open(DATA / "items.csv"))}
    out = []
    for n in (0, 10, 20, 40):
        subsets = {"train": [], "test": []}
        fn = WORK / f"rapid-{n:02d}.parquet"
        p = pq.ParquetFile(fn)
        for batch in p.iter_batches(
            batch_size=8, columns=["prompt", "image", "coherence_heatmap"]
        ):
            for i in range(len(batch)):
                h = batch[2][i]
                if not h.is_valid:
                    continue
                vals = h.values.flatten().to_numpy().copy()
                if len(vals) == 0 or not np.isfinite(vals).all() or vals.max() <= 0:
                    continue
                img = batch[1][i].as_py()
                if Image.open(io.BytesIO(img["bytes"])).size != (1024, 1024):
                    continue
                name = img["path"]
                prompt = batch[0][i].as_py()
                ph = digest(" ".join(prompt.casefold().split()))
                if ph in reserved:
                    continue
                id = digest(name)[:16]
                partition = "train" if int(ph, 16) % 2 == 0 else "test"
                subsets[partition].append(
                    (
                        id,
                        name,
                        ph,
                        prompt,
                        img["bytes"],
                        vals.reshape(len(h.values), -1),
                    )
                )
        print(n, len(subsets["train"]), len(subsets["test"]), flush=True)
        for split, items in subsets.items():
            for id, name, ph, prompt, data, heat in sorted(items, key=lambda x: x[0])[
                :32
            ]:
                img = Image.open(io.BytesIO(data)).convert("RGB")
                fp = hashlib.sha256(img.tobytes()).hexdigest()
                assert fp not in seen
                seen.add(fp)
                assert heat.shape == (img.height, img.width)
                img.thumbnail((512, 512), Image.Resampling.LANCZOS)
                img.save(FRESH / "images" / (id + ".jpg"), quality=95)
                (FRESH / "inputs" / (id + ".txt")).write_text(prompt)
                np.save(FRESH / "maps" / (id + ".npy"), heat)
                out.append(
                    dict(
                        id=id,
                        split=split,
                        filename=name,
                        shard=n,
                        prompt_hash=ph,
                        pixels_sha256=fp,
                    )
                )
    assert len(set(r["id"] for r in out)) == len(out)
    with open(DATA / "fresh_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print(len(out), "items")


if __name__ == "__main__":
    main()
