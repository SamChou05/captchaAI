"""Render the two-view packet from a local Princeton SchellingData archive."""

import argparse
import ctypes
import io
import json
import subprocess
import tempfile
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
SEED = 120462


@cache
def ray_kernel():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "depth.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(BASE / "depth.cpp"),
                "-o",
                str(target),
            ],
            check=True,
        )
        kernel = ctypes.CDLL(str(target)).intersect
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    kernel.restype = None
    kernel.argtypes = (integer, pointer, pointer, integer, integer, pointer, pointer)
    return kernel


def mesh(archive, k):
    data = io.BytesIO(archive.read(f"SchellingData/Meshes/{k}.off"))
    assert data.readline().strip() == b"OFF"
    nv, nf, _ = map(int, data.readline().split())
    v = np.loadtxt(data, max_rows=nv)
    f = np.loadtxt(data, max_rows=nf, dtype=np.int32)
    assert v.shape == (nv, 3) and np.all(f[:, 0] == 3)
    assert f[:, 1:4].max() < nv and f[:, 1:4].min() >= 0
    return v, np.ascontiguousarray(f[:, 1:4])


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def camera(v, yaw, pitch, roll):
    a, b, g = np.deg2rad([yaw, pitch, roll])
    w = np.array([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)])
    r = np.array([np.cos(a), 0.0, -np.sin(a)])
    d = np.cross(r, w)
    rotation = np.array(
        [r * np.cos(g) - d * np.sin(g), r * np.sin(g) + d * np.cos(g), w]
    )
    projected = v @ rotation.T
    scale = 272 / np.ptp(projected[:, :2], axis=0).max()
    shift = np.zeros(3)
    shift[:2] = (
        149.5
        - scale * (projected[:, :2].max(axis=0) + projected[:, :2].min(axis=0)) / 2
    )
    return {"rotation": rotation.tolist(), "scale": scale, "shift": shift.tolist()}


def project(points, cam):
    return points @ np.array(cam["rotation"]).T * cam["scale"] + cam["shift"]


def unproject(points, cam):
    return ((points - cam["shift"]) / cam["scale"]) @ cam["rotation"]


def prepare(v, f, cam):
    p = project(v, cam)
    triangles = p[f]
    normals = np.zeros_like(v)
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    for i in range(3):
        np.add.at(normals, f[:, i], face_normals)
    normals = normalize(normals)
    normals[normals[:, 2] < 0] *= -1
    intensity = (
        0.45
        + 0.48 * np.maximum(normals @ normalize(np.array([-0.6, -0.75, 0.8])), 0)
        + 0.15 * np.maximum(normals @ normalize(np.array([-0.3, -0.38, 0.9])), 0) ** 18
    )
    return np.ascontiguousarray(np.column_stack((p, intensity)))


def cast(f, p, xy=None):
    if xy is None:
        out = np.full((300, 300, 2), -np.inf)
        n = 0
    else:
        xy = np.ascontiguousarray(xy, dtype=float).reshape(-1, 2)
        n = len(xy)
        out = np.full((n, 2), -np.inf)
    ray_kernel()(
        len(f),
        f.ctypes.data,
        p.ctypes.data,
        300,
        n,
        None if xy is None else xy.ctypes.data,
        out.ctypes.data,
    )
    return out


def picture(p, f):
    v = cast(f, p)
    mask = np.isfinite(v[:, :, 0])
    rgb = np.empty((300, 300, 3), dtype=np.uint8)
    rgb[:] = (244, 244, 237)
    rgb[mask] = np.clip(v[mask, 1, None] * [115, 196, 209], 0, 255)
    assert mask.sum() > 200
    return Image.fromarray(rgb)


def panel(img, label):
    canvas = Image.new("RGB", (345, 352), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 2), label, fill="black", font_size=15)
    g = ImageDraw.Draw(img, "RGBA")
    x, y = 30, 40
    for tick in [*range(0, 300, 25), 299]:
        g.line((tick, 0, tick, 299), fill=(26, 35, 45, 32))
        g.line((0, tick, 299, tick), fill=(26, 35, 45, 32))
        draw.text(
            (x + tick, y - 10), str(tick), anchor="mm", fill="black", font_size=11
        )
        draw.text((x - 5, y + tick), str(tick), anchor="rm", fill="black", font_size=11)
    canvas.paste(img, (x, y))
    return canvas


INSTRUCTIONS = """Meet me on the toy

Each numbered picture shows the same object from two directions, A and B. Imagine strangers independently choosing one memorable spot on the object. Pick the specific spot you think they would be most likely to choose, visible in both views. Report its location in each view. The two locations should touch the exact same physical point on the surface.

Use the grid printed separately on each view. Give [x,y] in integer pixels. x increases to the right and y increases downward, each from 0 to 299. The grid lines are 25 pixels apart except the last interval. Aim on the colored surface. You may choose any location between the lines.

View P001.png through P060.png in order, once per pair. Use only your own visual judgment and the material in this folder. Make one first-attempt choice per pair, including a best guess if uncertain. Save responses.jsonl with one object per line, containing exactly item_id (matching filename without extension), a ([x,y] in A) and b ([x,y] in B)."""


def build(archive, output):
    (output / "blind").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ids = np.concatenate(
        [
            rng.choice(np.arange(start, start + 20), 3, replace=False)
            for start in range(1, 401, 20)
        ]
    )
    rng.shuffle(ids)
    overview = Image.new("RGB", (960, 1200), "white")
    draw = ImageDraw.Draw(overview)
    manifest = []
    for i, k in enumerate(ids):
        k = int(k)
        item = f"P{i + 1:03d}"
        v, f = mesh(archive, k)
        yaw = rng.uniform(0, 360)
        turn = rng.choice([-1, 1]) * rng.uniform(48, 72)
        cam_a = camera(v, yaw, rng.uniform(5, 28), rng.uniform(-12, 12))
        cam_b = camera(v, yaw + turn, rng.uniform(-5, 25), rng.uniform(-20, 20))
        row = {
            "item_id": item,
            "model": k,
            "block": (k - 1) // 20 + 1,
            "a": cam_a,
            "b": cam_b,
        }
        manifest.append(row)
        joined = Image.new("RGB", (690, 352), "white")
        for j, side in enumerate(("a", "b")):
            panel_img = picture(prepare(v, f, row[side]), f)
            ox, oy = (i % 6) * 160, (i // 6) * 120
            overview.paste(panel_img.resize((80, 80)), (ox + 80 * j, oy))
            joined.paste(panel(panel_img, f"{item}   {side.upper()}"), (j * 345, 0))
        draw.text((ox + 3, oy + 84), f"{item}  mesh {k}", fill="black")
        joined.save(output / "blind" / f"{item}.png")
    overview.save(output / "overview.png")
    (output / "blind" / "instructions.txt").write_text(INSTRUCTIONS + "\n")
    (output / "manifest.json").write_text(json.dumps({"seed": SEED, "items": manifest}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        build(archive, args.output)
