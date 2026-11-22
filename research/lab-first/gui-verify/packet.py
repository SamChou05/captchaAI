"""Build a screenshot-only packet before inspecting per-item outcomes."""

import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "deps"))
import pyarrow.parquet as pq
from PIL import Image


def order(task):
    return hashlib.sha256(("final-only/18031/" + task).encode()).hexdigest()


def main():
    raw = HERE / "raw"
    private = HERE / "private"
    public = HERE / "blind"
    private.mkdir(exist_ok=True)
    public.mkdir(exist_ok=True)
    candidates = []
    for f in sorted(raw.glob("*of-00002.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(
            batch_size=4, columns=["task_id", "instruction", "screenshots"]
        ):
            for row in batch.to_pylist():
                photo = row.pop("screenshots")[-1]["bytes"]
                candidates.append(
                    (order(row["task_id"]), row["task_id"], row["instruction"], photo)
                )
    assert len(candidates) == 106
    chosen = sorted(candidates)[:48]
    items = []
    key = []
    for token, task, text, pic in chosen:
        path = public / (token[:12] + ".png")
        path.write_bytes(pic)
        items.append(dict(id=token[:12], instruction=text))
        key.append(task)
    (public / "items.json").write_text(json.dumps(items, indent=2))
    (private / "order.json").write_text(json.dumps(key, indent=2))
    (public / "instructions.md").write_text(
        "For each task, see only the user instruction and the last recorded screenshot. Estimate the probability (integer 0–100) that the agent successfully completed the full task as a reviewer of its entire trajectory would judge. Mark the screenshot evidence P if it conclusively supports success, F if it conclusively shows failure, U if insufficient for either. Judge the outcome, taking stated constraints literally. For a question that requires communicating an answer, the screenshot has to show that the answer was provided to establish success. Provide a best estimate for every item. Write 48 CSV rows in item order with columns probability,evidence and no header.\n"
    )
    # Save view-sized previews for the investigator; original bytes above for replication.
    thumbs = private / "view"
    thumbs.mkdir(exist_ok=True)
    for n, (_, _, _, pic) in enumerate(chosen):
        im = Image.open(io.BytesIO(pic)).convert("RGB")
        im.thumbnail((960, 600), Image.Resampling.LANCZOS)
        im.save(thumbs / f"{n:02d}.jpg", quality=93)


if __name__ == "__main__":
    main()
