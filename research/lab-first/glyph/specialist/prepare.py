"""Materialize every reference image and official crop in benchmark order."""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import CODE, ROOT

sys.path.insert(0, str(CODE))
from textverifier.evaluate import crop_for_row


def main():
    for name in ["images", "crops"]:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    images = set()
    source = pq.ParquetFile(ROOT / "images.parquet")
    for batch in source.iter_batches(batch_size=8):
        for record in batch.to_pylist():
            id = record["image_id"]
            assert id not in images and record["image_path"] == f"images/{id}.png"
            images.add(id)
            (ROOT / record["image_path"]).write_bytes(record["image"]["bytes"])
    rows = pq.read_table(ROOT / "annotations.parquet").to_pylist()
    assert len(rows) == len({r["sample_id"] for r in rows}) == 7127
    assert sum(v["render_error"] for v in rows) == 608
    assert {r["image_id"] for r in rows} <= images and len(images) == 299
    current = None
    out = ROOT / "manifest.tmp"
    with out.open("w") as fp:
        for index, r in enumerate(rows):
            path = ROOT / r["image_path"]
            if path != current:
                with Image.open(path) as f:
                    assert f.mode == "RGB" and f.size == (1024, 1024)
                    source_image = f.copy()
                current = path
            assert r["sample_id"] == f"{r['image_id']}-{r['item_index']:04}"
            item = crop_for_row(source_image, r["rect"])
            target = "crops/" + r["sample_id"] + ".png"
            item.save(ROOT / target, compress_level=1)
            print(
                json.dumps(
                    dict(row=index, **r, crop_path=target, image=r["image_path"]),
                    ensure_ascii=False,
                ),
                file=fp,
            )
    out.replace(ROOT / "manifest.jsonl")
    # The upstream integrity check requires its exact annotation schema.
    tmp = ROOT / "annotations.tmp"
    with tmp.open("w") as f:
        for row in rows:
            row["image"] = row.pop("image_path")
            print(json.dumps(row, ensure_ascii=False), file=f)
    tmp.replace(ROOT / "annotations.jsonl")
    errors = sum(r["render_error"] for r in rows)
    stats = {
        "images": len(images),
        "character_crops": len(rows),
        "render_errors": errors,
        "render_correct": len(rows) - errors,
    }
    (ROOT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(len(rows), len(images))


if __name__ == "__main__":
    main()
