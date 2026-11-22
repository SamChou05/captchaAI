"""Supply count-blind proposals for a later count-informed comparison."""

import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

WORK = Path(".work")


def main(model_dir, full=False):
    torch.set_num_threads(3)
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_dir, local_files_only=True, disable_custom_kernels=True
    ).eval()
    proc.image_processor.size = {"shortest_edge": 640, "longest_edge": 768}
    if full:
        from penguins import unpack_pictures

        originals = unpack_pictures()
    rows = []
    for n in ["penguins"] if full else ["penguins", "pixmo", "pascal"]:
        rows += json.loads((WORK / f"{n}.json").read_text())
    path = Path("dino_full.jsonl" if full else "dino.jsonl")
    done = {r["id"] for r in map(json.loads, path.open())} if path.exists() else set()
    with path.open("a") as f, torch.inference_mode():
        for row in rows:
            uid = row["id"]
            if uid in done:
                continue
            source = io.BytesIO(originals[uid]) if full else WORK / "imgs" / f"{uid}.png"
            im = Image.open(source).convert("RGB")
            label = "penguin" if row["task"] == "penguin" else row["label"].lower()
            inputs = proc(images=im, text=label + ".", return_tensors="pt")
            res = model(**inputs)
            score = res.logits[0, :, 1 : len(inputs["input_ids"][0]) - 2].sigmoid().amax(1)
            boxes = res.pred_boxes[0]
            corners = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
            use = nms(corners, score, 0.45)
            if full:
                lo = torch.tensor(row["box"][:2])
                size = torch.tensor([row["width"], row["height"]])
                boxes = boxes * torch.tensor([im.width, im.height, im.width, im.height])
                boxes[:, :2] -= lo
                boxes = boxes / torch.cat([size, size])
                ctr = boxes[use, :2]
                use = use[((ctr >= 0) & (ctr < 1)).all(1)]
            use = use[:24]
            ans = dict(id=uid, score=score[use].tolist(), boxes=boxes[use].tolist())
            f.write(json.dumps(ans) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1], "--full-frame" in sys.argv)
