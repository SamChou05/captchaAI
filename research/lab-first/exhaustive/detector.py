"""Local RF-DETR-Seg-Large detector scores for the original and a local crop."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import box_convert, box_iou
from transformers import AutoImageProcessor, AutoModelForInstanceSegmentation


def views(image, box):
    x1, y1, x2, y2 = box
    w, h = image.size
    margin = max(12, max(x2 - x1, y2 - y1))
    bounds = (max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin))
    return [image, image.crop(bounds)], [box, [v - bounds[i % 2] for i, v in enumerate(box)]]


def features(output, images, boxes, cat):
    result = []
    for logits, pred, image, box in zip(
        output.logits.cpu(), output.pred_boxes.cpu(), images, boxes
    ):
        prob = logits.sigmoid()
        same = prob[:, cat]
        any_class = prob.max(dim=1).values
        boxes_xyxy = box_convert(pred, "cxcywh", "xyxy").clamp(0, 1)
        target = torch.tensor([box]) / torch.tensor(image.size * 2)
        iou = box_iou(boxes_xyxy, target)[:, 0]
        # First score measures the strongest same-class ordinary localization.
        result.extend(
            [
                float((same * (iou >= 0.5)).max()),
                float((iou * same).max()),
                float((iou * any_class).max()),
            ]
        )
    return result


@torch.inference_mode()
def main(directory):
    torch.set_num_threads(3)
    proc = AutoImageProcessor.from_pretrained(directory)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForInstanceSegmentation.from_pretrained(directory).eval().to(device)
    cats = {v.replace(" ", ""): k for k, v in model.config.id2label.items()}
    path = Path("detector.jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as out:
        for r in map(json.loads, Path("sample.jsonl").read_text().splitlines()):
            if r["id"] in done:
                continue
            with Image.open(Path("images") / r["image"]) as image:
                inputs, boxes = views(image.convert("RGB"), r["bbox"])
            output = model(**proc(images=inputs, return_tensors="pt").to(device))
            scores = features(output, inputs, boxes, cats[r["class"]])
            print(
                json.dumps({"id": r["id"], "rf": [round(s, 7) for s in scores]}),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
