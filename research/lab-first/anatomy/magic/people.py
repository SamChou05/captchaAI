"""Count visible people with a frozen COCO detector to audit the crowd rule."""

import hashlib
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    torch.set_num_threads(2)
    rows = json.loads(Path("cohort.json").read_text())
    path = Path(".work/yolo11n.pt")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    )
    model = YOLO(path)
    with open("people.jsonl", "w") as f:
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            images = [str(Path(".work/candidates") / r["file"]) for r in batch]
            results = model.predict(
                images,
                imgsz=640,
                conf=0.25,
                iou=0.7,
                classes=[0],
                device="cpu",
                verbose=False,
            )
            for r, v in zip(batch, results, strict=True):
                f.write(json.dumps(dict(file=r["file"], count=len(v.boxes))) + "\n")


if __name__ == "__main__":
    main()
