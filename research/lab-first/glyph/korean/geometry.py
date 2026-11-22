"""Nearest rendered syllable in three independent macOS system typefaces."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont
from scipy.ndimage import gaussian_filter

from pictures import CACHE, ROOT

FONTS = [
    "AppleSDGothicNeo.ttc",
    "Supplemental/AppleGothic.ttf",
    "Supplemental/AppleMyungjo.ttf",
]
N = 11172
START = 0xAC00
BIN = 32


def standard(ink):
    y, x = np.nonzero(ink > 127)
    if not len(y):
        return np.zeros((BIN, BIN), np.uint8)
    core = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
    return np.array(Image.fromarray(core).resize((BIN, BIN), Image.Resampling.LANCZOS))


def bank(location):
    path = Path("/System/Library/Fonts") / location
    font = ImageFont.truetype(str(path), 88)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    dump = CACHE / f"{sha}.npy"
    if not dump.exists():
        arr = np.zeros((N, BIN, BIN), dtype=np.uint8)
        missing = bytes(font.getmask(chr(0x10FFFE), mode="L"))
        for j in range(N):
            mask = font.getmask(chr(START + j), mode="L")
            im = bytes(mask)
            if im != missing:
                arr[j] = standard(np.frombuffer(im, np.uint8).reshape(mask.size[::-1]))
        np.save(dump, arr)
    mat = np.load(dump)
    n_valid = int((mat.max(axis=(1, 2)) > 0).sum())
    meta = {"font": location, "face": font.getname(), "sha256": sha, "covers": n_valid}
    print(meta, flush=True)
    return meta, mat


def blur(img):
    f = gaussian_filter(img.astype(np.float32) / 255.0, (0, 0.72, 0.72))
    return f.reshape(len(f), -1)


def norm(x):
    return x / np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))


def main():
    data = json.loads((CACHE / "manifest.json").read_text())
    z = []
    for r in data:
        with Image.open(CACHE / "images" / (r["id"] + ".png")) as im:
            z.append(standard(255 - np.asarray(im)))
    query = blur(np.stack(z))
    order = np.arange(len(query))
    target = np.array([ord(r["target"]) - START for r in data])
    matrices = []
    guesses = []
    models = []
    meta = []
    for name in FONTS:
        note, templates = bank(name)
        ref = blur(templates)
        cos = norm(query) @ norm(ref).T
        matrices.append(cos)
        guesses.append(cos.argmax(axis=1))
        meta.append(note)
        models.append(ref)
    mat = np.maximum.reduce(matrices)
    best = np.argmax(mat, axis=1)
    score = mat[order, best]
    true_score = mat[order, target]
    mat[order, best] = -1
    second = np.max(mat, axis=1)
    chosen = np.stack([s[order, best] for s in matrices]).argmax(axis=0)
    archive = []
    for j, case in enumerate(data):
        ref = models[chosen[j]][best[j]]
        error = query[j] - ref
        extra = float(np.maximum(error, 0).sum() / query[j].sum())
        missing = float(np.maximum(-error, 0).sum() / ref.sum())
        agree = sum(int(g[j] == best[j]) for g in guesses)
        record = {
            "id": case["id"],
            "reading": chr(START + best[j]),
            "font": int(chosen[j]),
            "score": float(score[j]),
            "target_score": float(true_score[j]),
            "margin": float(score[j] - second[j]),
            "font_agreement": agree,
            "unexplained": extra,
            "missing": missing,
        }
        archive.append(record)
    (ROOT / "font_info.json").write_text(json.dumps(meta, indent=2) + "\n")
    (ROOT / "geometry.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in archive)
    )


if __name__ == "__main__":
    main()
