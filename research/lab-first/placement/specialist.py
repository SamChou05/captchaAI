"""Score candidate placements with the released SimOPA and PlacementDETR networks."""

import json
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

from assets import ROOT, path
from sample import load
from weights import WEIGHTS

sys.path.insert(0, str(WEIGHTS))
from model import IMG_MEAN, IMG_STD, MultiScaleBackbone, PlacementDETR
from object_place_net import ObjectPlaceNet


def create():
    # Populate the standard Torch cache from the verified download.
    torch.hub.set_dir(str(WEIGHTS))
    (WEIGHTS / "checkpoints").mkdir(exist_ok=True)
    fn = WEIGHTS / "resnet50-11ad3fa6.pth"
    dst = WEIGHTS / "checkpoints" / fn.name
    if not dst.exists():
        dst.symlink_to(fn)
    backbone = MultiScaleBackbone().eval()
    decoders = {}
    for name in ("opa", "ho"):
        d = torch.load(WEIGHTS / (name + ".pth"), map_location="cpu", weights_only=True)
        dec = PlacementDETR(
            num_classes=len(d["classes"]),
            num_queries=d["model"]["query_offsets"].shape[0],
            use_cached_features=True,
        )
        dec.load_state_dict(d["model"])
        decoders[name] = (dec.eval(), d["classes"])
    sim = ObjectPlaceNet(False)
    sim.load_state_dict(
        torch.load(WEIGHTS / "SimOPA.pth", map_location="cpu", weights_only=True)
    )
    import torchvision.models as tv

    sopa = tv.resnet18()
    sopa.conv1 = torch.nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
    sopa.fc = torch.nn.Sequential(torch.nn.Linear(512, 2))
    states = torch.load(WEIGHTS / "SOPA.pth", map_location="cpu", weights_only=True)
    sopa.load_state_dict(states["state_dict"])
    return backbone, decoders, sim.eval(), sopa.eval()


def features(image, method, backbone):
    w, h = image.size
    size = min(w, h)
    x, y = (w - size) // 2, (h - size) // 2
    if method == "stretch":
        x = y = 0
    else:
        w = h = size
    data = image.crop((x, y, x + w, y + h)).resize(
        (512, 512), Image.Resampling.BILINEAR
    )
    hidden = backbone(normalize(to_tensor(data), IMG_MEAN, IMG_STD)[None])
    return hidden, (x, y, w, h)


def placements(model, cls, features, window):
    boxes, p = model(features, torch.tensor([cls]))
    boxes = boxes[0].numpy()
    corner = np.column_stack([boxes[:, :2], boxes[:, 2:] + boxes[:, :2]]).clip(0, 1)
    x, y, w, h = window
    scaled = corner * [w, h, w, h] + [x, y, x, y]
    conf = torch.sigmoid(p[0]).numpy().ravel()
    return scaled, conf


def iou(box, pred):
    x, y, w, h = box
    xy = np.maximum([x, y], pred[:, :2])
    end = np.minimum([x + w, y + h], pred[:, 2:])
    area = np.prod((end - xy).clip(0), axis=1)
    return area / (w * h + np.prod(pred[:, 2:] - pred[:, :2], axis=1) - area)


def tensor(r, key):
    with Image.open(path(r, key)) as img:
        img = img.convert("L" if key == "mask" else "RGB")
        return to_tensor(img.resize((256, 256), Image.Resampling.BILINEAR))


@torch.inference_mode()
def main(splits):
    torch.set_num_threads(3)
    backbone, decoders, sim, sopa = create()
    predictions = {}
    for split in splits:
        with (ROOT / f"{split}_specialist.jsonl").open("w") as out:
            for pair in load(split):
                first = pair[0]
                key = first["bg"], first["cat"]
                with Image.open(path(first, "background")) as im:
                    img = im.convert("RGB")
                if key not in predictions:
                    fields = {}
                    for method in ("crop", "stretch"):
                        hidden, window = features(img, method, backbone)
                        for name, (model, classes) in decoders.items():
                            fields[f"{name}_{method}"] = placements(
                                model, classes.index(first["cat"]), hidden, window
                            )
                    predictions[key] = fields
                binary = torch.stack(
                    [torch.cat([tensor(r, k) for k in ("image", "mask")]) for r in pair]
                )
                logits = sim(binary).numpy().tolist()
                orig = sopa(binary).numpy()
                scaled = binary.clone()
                scaled[:, :3] = normalize(scaled[:, :3], IMG_MEAN, IMG_STD)
                standard = sopa(scaled).numpy()
                for r, logit, raw, norm in zip(
                    pair, logits, orig, standard, strict=True
                ):
                    data = {
                        "id": r["id"],
                        "size": img.size,
                        "sim": logit[1] - logit[0],
                        "sopa_raw": float(raw[1] - raw[0]),
                        "sopa": float(norm[1] - norm[0]),
                    }
                    for k, (boxes, probs) in predictions[key].items():
                        vals = iou(r["box"], boxes)
                        data[k] = float(np.max(vals * probs))
                        data[k + "_top1"] = float(vals[np.argmax(probs)])
                    out.write(json.dumps(data) + "\n")
        print("finished", split, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["test", "train", "singles"])
