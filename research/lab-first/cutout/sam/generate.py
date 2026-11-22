"""Run frozen SAM 2.1 Tiny on RClicks' first taps and synthetic controls.

Run from the directory containing datasets, rclicks-HEAD, and sam2. The checkpoint
and data live outside this repository. See README.md for the schema.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Sam2Config, Sam2Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import describe, overlap

SHA256 = "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"
FOLDERS = {
    "GrabCut": ("data_GT", "boundary_GT"),
    "Berkeley": ("images", "masks"),
    "DAVIS": ("img", "gt"),
}


def human_queries(path):
    result = defaultdict(list)
    with path.open() as source:
        for i, row in enumerate(csv.DictReader(source)):
            if row["dataset"] in FOLDERS and row["click_type"] == "first":
                xywh = [int(row[k]) for k in ("x", "y", "w", "h")]
                # RClicks clips boundary taps to the last pixel before prediction.
                xywh[0] = np.clip(xywh[0], 0, xywh[2] - 1)
                xywh[1] = np.clip(xywh[1], 0, xywh[3] - 1)
                result[row["dataset"], row["full_stem"]].append(
                    (row["device"], i, *xywh)
                )
    return result


def synthetic_queries(key, mask):
    h, w = mask.shape
    fg = mask > 128
    distance = cv2.distanceTransform(np.pad(fg.astype("uint8"), 1), cv2.DIST_L2, 0)[
        1:-1, 1:-1
    ]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    result = [("center", 0, x, y, w, h)]
    if key[0] == "DAVIS":
        return result
    digest = hashlib.sha256(("rclicks-uniform-32|" + "/".join(key)).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    samples = rng.choice(np.flatnonzero(fg), 32)
    for i, position in enumerate(samples):
        result.append(("uniform", i, position % w, position // w, w, h))
    return result


def learned_queries(path):
    result = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            key = row["dataset"], str(row.get("full_stem", row.get("stem")))
            assert key not in result
            points = np.array(row["points"])
            assert points.shape == (128, 2)
            assert np.array_equal(points, points.astype(int))
            result[key] = points.astype(int)
    return result


def load_sample(dataset, stem):
    root = Path("datasets") / dataset
    image_dir, mask_dir = FOLDERS[dataset]
    (image_file,) = (root / image_dir).glob(stem + ".*")
    (mask_file,) = (root / mask_dir).glob(stem + ".*")
    image = cv2.cvtColor(cv2.imread(str(image_file)), cv2.COLOR_BGR2RGB)
    decoded = cv2.imread(str(mask_file))
    mask = (
        (decoded.max(axis=-1) > 0).astype("uint8") * 255
        if dataset == "DAVIS"
        else decoded[:, :, 0]
    )
    assert image.shape[:2] == mask.shape and (mask > 128).any()
    return image, mask


def preprocess(image, device):
    # Match Meta's ToTensor, square bilinear Resize, ImageNet Normalize order.
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(
        x, (1024, 1024), mode="bilinear", align_corners=False, antialias=True
    )
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device)


def predict_four(model, embeddings, xy, size, check):
    h, w = size
    points = torch.from_numpy(xy).to(embeddings[0].device, torch.float32)
    points = (points / points.new_tensor([w, h])) * 1024
    args = {
        "image_embeddings": embeddings,
        "input_points": points[None, :, None, :],
        "input_labels": torch.ones(
            (1, len(xy), 1), dtype=torch.int32, device=points.device
        ),
    }
    # SAM computes all four mask tokens in either public mode and then slices.
    # Collect the three ambiguity tokens and the actual dynamic single-mask output
    # from that same pass. Check both slices against the ordinary API on the first batch.
    decoder = model.mask_decoder
    dynamic = decoder._dynamic_multimask_via_stability

    def collect(masks, scores):
        solo, score = dynamic(masks, scores)
        return torch.cat((masks[:, :, 1:], solo), 2), torch.cat(
            (scores[:, :, 1:], score), 2
        )

    with patch.object(decoder, "_dynamic_multimask_via_stability", collect):
        out = model(**args, multimask_output=False)
    assert out.pred_masks.shape[2] == 4
    if check:
        for mode, sl in [(True, slice(0, 3)), (False, slice(3, 4))]:
            raw = model(**args, multimask_output=mode)
            torch.testing.assert_close(out.pred_masks[:, :, sl], raw.pred_masks)
            torch.testing.assert_close(out.iou_scores[:, :, sl], raw.iou_scores)
    low = out.pred_masks[0]
    high = F.interpolate(low, (h, w), mode="bilinear", align_corners=False)
    stable = (low > 1).float().sum((-1, -2)) / (low > -1).float().sum((-1, -2)).clamp(
        min=1
    )
    return high.cpu().numpy(), out.iou_scores[0].cpu().numpy(), stable.cpu().numpy()


def evaluate(model, image, truth, xy, batch_size, check):
    em = model.get_image_embeddings(preprocess(image, model.device))
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    batches = defaultdict(list)
    for idx in range(0, len(unique), batch_size):
        points = unique[idx : idx + batch_size]
        high, scores, stability = predict_four(
            model, em, points, truth.shape, check and idx == 0
        )
        names, feats = describe(high, scores, points, stability)
        iou = overlap(high > 0, truth)
        for key, value in {
            "features": feats[:, :3],
            "iou": iou[:, :3],
            "scores": scores[:, :3],
            "single_iou": iou[:, 3],
            "single_scores": scores[:, 3],
            "single_features": feats[:, 3],
        }.items():
            assert np.isfinite(value).all()
            batches[key].append(value)
    result = {key: np.concatenate(v)[inverse] for key, v in batches.items()}
    result["feature_names"] = names
    return result


def save(path, data):
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def combine(samples):
    names = samples[0]["feature_names"]
    assert all(np.array_equal(s["feature_names"], names) for s in samples)
    return {
        k: names if k == "feature_names" else np.concatenate([s[k] for s in samples])
        for k in samples[0]
    }


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    with (checkpoint / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA256
    config = Sam2Config.from_json_file(checkpoint / "config.json")
    model, info = Sam2Model.from_pretrained(
        checkpoint, config=config, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    model.to(args.device).eval()
    clicks = human_queries(args.clicks)
    learned = learned_queries(args.learned) if args.learned else None
    mode = "learned" if learned is not None else "base"
    if args.davis:
        mode = "test"
    cache = args.output / (mode + "_cache")
    cache.mkdir(parents=True, exist_ok=True)
    all_objects = []
    t = time.monotonic()
    checked = False
    for dataset in ["DAVIS"] if args.davis else ["GrabCut", "Berkeley"]:
        parts = []
        keys = sorted(k for k in clicks if k[0] == dataset)[: args.limit]
        for key in keys:
            stem = key[1]
            image, truth = load_sample(*key)
            h, w = truth.shape
            if learned is None:
                records = clicks[key] + synthetic_queries(key, truth)
            else:
                records = [
                    ("learned", i, x, y, w, h) for i, (x, y) in enumerate(learned[key])
                ]
            cols = dict(
                zip(("source", "row", "x", "y", "w", "h"), map(np.array, zip(*records)))
            )
            cols["dataset"] = np.full(len(records), dataset)
            cols["full_stem"] = np.full(len(records), stem)
            assert (cols["w"] == w).all() and (cols["h"] == h).all()
            xy = np.column_stack([cols["x"], cols["y"]])
            assert (xy >= 0).all() and (xy < [w, h]).all()
            path = cache / (dataset + "_" + stem + ".npz")
            if path.exists():
                with np.load(path) as f:
                    result = dict(f)
                assert all(np.array_equal(result[k], v) for k, v in cols.items())
            else:
                result = evaluate(model, image, truth, xy, args.batch, not checked)
                checked = True
                result.update(cols)
                save(path, result)
            parts.append(result)
            print(dataset, len(parts), stem, round(time.monotonic() - t, 1), flush=True)
        combined = combine(parts)
        save(args.output / f"{dataset}_{mode}.npz", combined)
        all_objects.append(combined)
    combined = combine(all_objects)
    if not args.davis:
        save(args.output / f"{mode}.npz", combined)
    print("finished", len(combined["row"]), round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    p.add_argument("--checkpoint", default=Path("sam2"), type=Path)
    p.add_argument(
        "--clicks", default=Path("rclicks-HEAD/datasets/clicks.csv"), type=Path
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--learned", type=Path)
    mode.add_argument("--davis", action="store_true")
    p.add_argument("--output", type=Path, default=Path("sam"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
