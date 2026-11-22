import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def read(p):
    return json.loads(Path(p).read_text())


def labels(kind, method):
    path = f"labels/{kind}_{method}_prompt_gemini.json"
    out = {}
    for key, value in read(path).items():
        page, num = re.search(r"(\d+)/(\d+)-", key).groups()
        name = f"{int(page)}:{int(num)}"
        assert name not in out
        out[name] = value
    return out


def raster(paths):
    data = []
    for name in paths:
        im = Image.open(Path("data") / name).convert("RGB")
        data.append(
            np.asarray(
                im.resize((160, 96), Image.Resampling.BILINEAR), dtype=np.float32
            )
            / 255
        )
    return data


def corr(a, b):
    x = a.ravel() - a.mean()
    y = b.ravel() - b.mean()
    return float(np.dot(x, y) / (1e-8 + np.linalg.norm(x) * np.linalg.norm(y)))


def invert_error(a, b):
    return 1 - float(abs(a - b).mean())


def f1(a, b):
    n = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / n if n else 1.0


def txt(paths, hashes):
    seq = []
    for src in paths:
        text = (Path("ocr") / (hashes[src] + ".txt")).read_text()
        seq.append(Counter(re.findall(r"\w+", text.lower())))
    return seq


def words(ref, guess):
    a, b = ref
    c, d = guess
    gain_ref, lose_ref = b - a, a - b
    gain, lose = d - c, c - d
    matched = sum((gain_ref & gain).values()) + sum((lose_ref & lose).values())
    denom = sum(sum(x.values()) for x in [gain_ref, lose_ref, gain, lose])
    return {
        "ocr_delta": 2 * matched / denom if denom else 1.0,
        "ocr_after": f1(b, d),
        "ocr_gain": f1(gain_ref, gain),
        "ocr_loss": f1(lose_ref, lose),
        "ocr_change": 1 - f1(c, d),
    }


def pixel(ref, guess):
    a, b = ref
    c, d = guess
    gold = b - a
    delta = d - c
    ma = abs(gold).max(axis=2) > 16 / 255
    mb = abs(delta).max(axis=2) > 16 / 255
    fraction = float(mb.mean())
    dice = float(2 * (ma & mb).sum() / (ma.sum() + mb.sum() + 1e-8))
    return {
        "state_change": int(fraction > 0.001),
        "pixel_fraction": fraction,
        "area_fit": 1 - abs(float(ma.mean()) - fraction),
        "pixel_before": invert_error(a, c),
        "pixel_after": invert_error(b, d),
        "post_corr": corr(b, d),
        "delta_corr": corr(gold, delta),
        "delta_area_overlap": dice,
        "delta_magnitude": corr(abs(gold), abs(delta)),
    }


def main():
    rows = read("manifest.json")
    hashes = read("digests.json")
    binary = {m: labels("failure", m) for m in ["direct", "mark"]}
    comp = labels("compare", "mark")
    output = []
    for row in rows:
        pixels = raster(row["reference"])
        text = txt(row["reference"], hashes)
        code = row["id"]
        rec = {
            "id": code,
            "site": row["site"],
            "pref": 1 - int(comp[code]),
            "labels": [],
            "features": [],
        }
        for k in ["direct", "mark"]:
            paths = row[k]
            features = pixel(pixels, raster(paths))
            features.update(words(text, txt(paths, hashes)))
            features["bytes_changed"] = int(hashes[paths[0]] != hashes[paths[1]])
            rec["features"].append(features)
            failure, unusable = map(int, binary[k][code].split("/"))
            assert unusable in [0, 1]
            rec["labels"].append({"failure": failure, "usable": 1 - unusable})
        output.append(rec)
    Path("items.json").write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
