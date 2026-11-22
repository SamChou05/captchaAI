"""Build stimulus-only features and reproduce the authors' max(TIME) outcome."""

import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PAIR = ["img_name", "tgt_id"]
TASK = [*PAIR, "cue"]


def tokens(text):
    return re.findall(r"\w+", str(text).lower())


def extract(row):
    image = cv2.imread(f"data/vsgui10k-images/{row.img_name}")
    h, w = image.shape[:2]
    x, y, bw, bh = row.tgt_x, row.tgt_y, row.tgt_width, row.tgt_height
    cx, cy = x + bw / 2, y + bh / 2
    target = tokens(row.tgt_text)
    out = {
        "img_name": row.img_name,
        "tgt_id": row.tgt_id,
        "cx": cx,
        "cy": cy,
        "width": bw,
        "height": bh,
        "area": bw * bh,
        "pxarea": bw * bh * w * h,
        "xcenter": abs(cx - 0.5),
        "ycenter": abs(cy - 0.5),
        "distance": np.hypot((cx - 0.5) * w, (cy - 0.5) * h),
        "screen_width": w,
        "screen_height": h,
        "chars": len(str(row.tgt_text)),
        "words": len(target),
        "color": str(row.tgt_color),
    }
    words = []
    with open(f"ocr/{Path(row.img_name).stem}.tsv") as file:
        for r in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            if float(r["conf"]) < 20:
                continue
            wx = (int(r["left"]) + int(r["width"]) / 2) / w
            wy = (int(r["top"]) + int(r["height"]) / 2) / h
            inside = x <= wx <= x + bw and y <= wy <= y + bh
            for t in tokens(r["text"]):
                sim = max(
                    (SequenceMatcher(None, q, t).ratio() for q in target), default=0
                )
                words.append((inside, sim, int(r["height"]), float(r["conf"])))
    for loc in (0, 1):
        group = [r for r in words if r[0] == loc]
        out[f"ocr_n{loc}"] = len(group)
        out[f"ocr_sim{loc}"] = max((r[1] for r in group), default=0)
        out[f"ocr_exact{loc}"] = sum(r[1] == 1 for r in group)
        out[f"ocr_near{loc}"] = sum(r[1] >= 0.75 for r in group)
        out[f"ocr_h{loc}"] = max((r[2] for r in group), default=0)
        out[f"ocr_conf{loc}"] = max((r[3] for r in group), default=0)
    image = cv2.resize(
        image,
        (round(w * 320 / max(w, h)), round(h * 320 / max(w, h))),
        interpolation=cv2.INTER_AREA,
    )
    h, w = image.shape[:2]
    x0, y0 = np.clip([int(x * w), int(y * h)], 0, [w - 1, h - 1])
    x1, y1 = np.clip(
        [round((x + bw) * w), round((y + bh) * h)], [x0 + 1, y0 + 1], [w, h]
    )
    box = np.s_[y0:y1, x0:x1]
    around = np.s_[max(y0 - 10, 0) : y1 + 10, max(0, x0 - 10) : x1 + 10]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    maps = {
        "intensity": gray,
        "edges": cv2.Canny(gray, 50, 150),
        "saturation": cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1],
    }
    for sigma in (2, 10):
        maps[f"contrast{sigma}"] = cv2.absdiff(
            image, cv2.GaussianBlur(image, (0, 0), sigma)
        ).mean(-1)
    for name, mat in maps.items():
        out[name] = float(mat[box].mean())
        out[name + "_local"] = float(mat[box].mean() - mat[around].mean())
        out[name + "_global"] = float(mat[box].mean() - mat.mean())
    match = cv2.matchTemplate(gray, gray[box], cv2.TM_CCOEFF_NORMED)
    match[max(0, y0 - (y1 - y0)) : y1, max(0, x0 - (x1 - x0)) : x1] = 0
    out["distractor_sim"] = float(match.max())
    out["ndistractors"] = float((match > 0.7).mean())
    return out


def main():
    cv2.setNumThreads(1)
    raw = pd.read_csv("data/vsgui10k_fixations.csv", low_memory=False)
    raw = raw[(raw.img_type == 2) & ~raw.absent]
    trials = (
        raw.groupby([*TASK, "pid", "category", "new_img_name"]).TIME.max().reset_index()
    )
    trials = trials.sort_values("new_img_name").drop_duplicates([*TASK, "pid"])
    trials = trials[trials.TIME > 0].drop(columns="new_img_name")
    trials.to_csv("trials.csv", index=False)
    features = pd.DataFrame(
        [extract(r) for r in raw.drop_duplicates(PAIR).itertuples()]
    )
    aim = pd.read_csv("data/vsgui10k_aim_results.csv").filter(
        regex=r"^img_name$|^m\d+_\d+$"
    )
    features.merge(aim, on="img_name", how="left", validate="many_to_one").to_csv(
        "features.csv", index=False
    )


def seek():
    table = None
    for source in ["pred", "sft"]:
        feats = []
        for r in json.loads(Path(source + ".json").read_text()):
            # Use model-generated points only, excluding ground-truth scanpaths and durations.
            coords = np.array(r["prediction"], dtype=float).reshape(-1, 2)
            center = np.array(
                [
                    r["target_x"] + r["target_width"] / 2,
                    r["target_y"] + r["target_height"] / 2,
                ]
            )
            scale = np.array([r["width"], r["height"]])
            dist = np.linalg.norm((coords - center) / scale, axis=1)
            feats.append(
                {
                    "image": Path(r["image"]).stem,
                    "tgt_id": r["target_id"][4:],
                    source + "_count": len(coords),
                    source + "_last": dist[-1] if dist.size else 1,
                    source + "_nearest": min(dist, default=1),
                    source + "_travel": np.linalg.norm(
                        np.diff(coords / scale, axis=0), axis=1
                    ).sum(),
                }
            )
        part = pd.DataFrame(feats).groupby(["image", "tgt_id"]).mean()
        table = part if table is None else table.join(part)
    vlm = []
    for r in map(json.loads, Path("vlm.jsonl").read_text().splitlines()):
        t, x, y = r["answer"]
        vlm.append(
            {
                "image": r["image"],
                "tgt_id": r["id"],
                "vlm_time": t,
                "vlm_x": x / 1000,
                "vlm_y": y / 1000,
            }
        )
    vlm = pd.DataFrame(vlm).set_index(["image", "tgt_id"])
    assert len(table) == 158 and len(vlm) >= 154
    table.join(vlm, how="inner").to_csv("seek.csv")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        seek()
    else:
        main()
