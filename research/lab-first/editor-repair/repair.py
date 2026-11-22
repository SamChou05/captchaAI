"""Evaluate one Big LaMa refill per chosen spatial mask on an existing fill."""

import hashlib
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

FRAC = 0.3
DRAWS = 4


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def tensor(a):
    return (
        torch.from_numpy(a.copy()).to(torch.float32).permute(2, 0, 1).contiguous()[None]
        / 255
    )


def paths(row):
    uid = row["id"]
    name = uid + ".png"
    root = Path(row["split"])
    fill = rgb(root / "images" / name)
    photo = rgb(Path("aligned", name))
    hole = np.array(Image.open(root / "masks" / name)) > 0
    human = np.array(Image.open(root / "labels" / name)) > 0
    assert hole.any()
    human = human & hole
    with np.load(Path("detected", uid + ".npz")) as f:
        pal = {k: f[k] for k in ["pal22", "pal23"]}
    return fill, photo, hole, human, pal


def proposals(hole, human, pal, uid):
    p = (pal["pal22"] + pal["pal23"]) / 2
    y, x = np.where(hole)
    strength = p[hole]
    budget = max(1, round(FRAC * len(y)))
    radius2 = budget / np.pi
    empty = np.zeros_like(hole)

    def top(score):
        rank = np.argsort(-score, kind="stable")[:budget]
        arr = empty.copy()
        arr[y[rank], x[rank]] = True
        return arr

    masks = {"input": empty, "whole": hole, "human_mask": human}
    masks.update({k: (v > 0.5) & hole for k, v in pal.items()})
    masks["mean"] = (p > 0.5) & hole
    masks["top30"] = top(strength)
    marks = {}

    def by_point(prefix, suffix, index):
        for which in ["disk", "guided"]:
            name = prefix + "_" + which + suffix
            if index is None:
                masks[name] = empty
            else:
                distance = (y - y[index]) ** 2 + (x - x[index]) ** 2
                score = -distance / (2 * radius2)
                if which == "guided":
                    score = score + strength
                masks[name] = top(score)
        if index is not None:
            marks[prefix + suffix] = [int(x[index]), int(y[index])]

    by_point("auto", "", int(np.argmax(strength)))
    ids = np.flatnonzero(human[hole])
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "little")
    )
    for i in range(DRAWS):
        suffix = "_" + str(i)
        by_point("human", suffix, rng.choice(ids) if len(ids) else None)
        by_point("random", suffix, rng.integers(len(y)) if len(ids) else None)
    return masks, marks


def refill(model, base, mask, original):
    if not mask.any():
        return original
    m = torch.from_numpy(mask.astype("float32"))[None, None].to(base.device)
    predicted = model(base, m)
    assert torch.isfinite(predicted).all()
    im = (
        (255 * predicted[0])
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    assert np.array_equal(im[~mask], original[~mask])
    return im


@torch.inference_mode()
def evaluate(row, model, metric, device):
    fill, photo, hole, human, pal = paths(row)
    masks, marks = proposals(hole, human, pal, row["id"])
    base = tensor(fill).to(device)
    ref = tensor(photo).to(device)
    scores = {}
    folder = Path("renders", row["id"])
    cache = {}
    for k, mask in masks.items():
        key = mask.tobytes()
        if key in cache:
            result, im = cache[key]
        else:
            im = refill(model, base, mask, fill)
            similarity = metric(tensor(im).to(device), ref, normalize=True).item()
            l1 = float(np.abs(im.astype("int16") - photo)[hole].mean())
            union = int((mask | human).sum())
            result = {
                "lpips": similarity,
                "hole_mae": l1,
                "edit_pixels": int(mask.sum()),
                "iou": int((mask & human).sum()) / union if union else 1.0,
            }
            cache[key] = result, im
        scores[k] = result
        save = (
            row["split"] == "test"
            and k != "input"
            and not k.startswith("random")
            and not k.endswith(("_1", "_2", "_3"))
        )
        if save:
            folder.mkdir(exist_ok=True, parents=True)
            Image.fromarray(im).save(folder / (k + ".png"), compress_level=1)
    return {
        **row,
        "human_pixels": int(human.sum()),
        "hole_pixels": int(hole.sum()),
        "marks": marks,
        "scores": scores,
    }


def main(device, limit):
    torch.set_num_threads(2)
    model = torch.jit.load("lama.pt", map_location=device).eval()
    metric = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    path = Path("metrics.jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as out, Path("manifest.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["id"] in done:
                continue
            record = evaluate(row, model, metric, device)
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
            print(row["id"], flush=True)
            limit -= 1
            if not limit:
                break


SIZE = 102


def read(name):
    return {
        r["id"]: r
        for r in map(json.loads, Path(name + ".jsonl").read_text().splitlines())
    }


def box(point):
    xy = np.rint(np.array(point) * 512 - SIZE / 2).astype(int).clip(0, 512 - SIZE)
    return xy, xy + SIZE


def agreement(point, targets):
    low, high = box(point)
    hits = 0
    for taps in targets:
        if not taps:
            continue
        xy = np.minimum(511, np.floor(512 * np.array(taps)))
        hits += np.any(np.all((xy >= low) & (xy < high), axis=-1))
    return int(hits)


@torch.inference_mode()
def repair_clicks(device):
    model = torch.jit.load("lama.pt", map_location=device).eval()
    rows, pal, qwen = read("clicks"), read("copal"), read("coqpoints")
    assert len(rows) == 58 and rows.keys() == pal.keys() == qwen.keys()
    with Path("cotargets.jsonl").open("w") as f:
        for uid, r in rows.items():
            targets = r["targets"]
            assert len(targets) == 15
            folder = Path("corenders", uid)
            folder.mkdir(exist_ok=True, parents=True)
            im = (
                Image.open(Path("coimages", uid + ".png"))
                .convert("RGB")
                .resize((512, 512))
            )
            im.save(folder / "input.png")
            orig = np.array(im)
            x = (
                torch.from_numpy(orig)
                .permute(2, 0, 1)[None]
                .to(device, dtype=torch.float32)
                .contiguous()
                / 255
            )
            points = {
                "human": r["human"],
                "pal": pal[uid]["point"],
                "qwen": qwen[uid]["point"],
            }
            hits = {k: agreement(p, targets) for k, p in points.items()}
            hits["center"] = agreement([0.5, 0.5], targets)
            hits["shuffled"] = float(
                np.mean(
                    [
                        agreement(v["human"], targets)
                        for i, v in rows.items()
                        if i != uid
                    ]
                )
            )
            for k, p in points.items():
                (left, top), (right, bottom) = box(p)
                mask = np.zeros((512, 512), bool)
                mask[top:bottom, left:right] = True
                y = refill(model, x, mask, orig)
                Image.fromarray(y).save(folder / (k + ".png"))
            print(
                json.dumps(
                    {
                        "id": uid,
                        "points": points,
                        "targets": 15,
                        "has_local": sum(bool(a) for a in targets),
                        "hits": hits,
                    }
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    if "--co" in sys.argv:
        repair_clicks(sys.argv[1])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10000)
