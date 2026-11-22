"""Extract the selected, prompt-disjoint RichHF items from pinned Parquet mirrors."""

from pathlib import Path
import csv, hashlib, io
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DATA = ROOT / "data"
SEED = "localized-v1"
TRAIN = 512


def digest(s):
    return hashlib.sha256((SEED + "|" + s).encode()).hexdigest()


def prompt_id(text):
    return digest(" ".join(text.casefold().split()))


def main():
    for folder in ("images", "maps", "inputs"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    DATA.mkdir(exist_ok=True)
    manifests = []
    seen_prompts = set()
    seen_pixels = set()
    for split, limit in [("test", 955), ("train", TRAIN)]:
        p = pq.ParquetFile(WORK / ("rich-" + split + ".parquet"))
        idx = p.read(columns=["filename", "caption"]).to_pylist()
        names = sorted(
            (
                row["filename"]
                for row in idx
                if prompt_id(row["caption"]) not in seen_prompts
            ),
            key=digest,
        )[:limit]
        assert len(set(names)) == limit
        names = set(names)
        seen = set()
        for b in p.iter_batches(
            batch_size=16,
            columns=[
                "filename",
                "image",
                "artifact_map",
                "caption",
                "artifact_score",
                "overall_score",
            ],
        ):
            for row in b.to_pylist():
                name = row["filename"]
                if name not in names:
                    continue
                id = digest(name)[:16]
                caption = row["caption"]
                seen.add(prompt_id(caption))
                im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                fp = hashlib.sha256(im.tobytes()).hexdigest()
                assert fp not in seen_pixels
                seen_pixels.add(fp)
                # Retain full frame, including non-square aspect ratios.
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                im.save(WORK / "images" / (id + ".jpg"), quality=95)
                hm = Image.open(io.BytesIO(row["artifact_map"]["bytes"])).convert("L")
                assert hm.size == (512, 512)
                hm.save(WORK / "maps" / (id + ".png"))
                (WORK / "inputs" / (id + ".txt")).write_text(caption)
                manifests.append(
                    dict(
                        id=id,
                        split=split,
                        filename=name,
                        prompt_hash=prompt_id(caption),
                        pixels_sha256=fp,
                        artifact_score=row["artifact_score"],
                        overall_score=row["overall_score"],
                    )
                )
        seen_prompts.update(seen)
    with (DATA / "items.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifests[0].keys())
        writer.writeheader()
        writer.writerows(sorted(manifests, key=lambda r: r["id"]))
    print(len(manifests), "images", len(seen_prompts), "prompts")


if __name__ == "__main__":
    main()
