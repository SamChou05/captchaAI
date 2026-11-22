"""Rasterize HouseCorr3D meshes in orthographic cameras and prepare SOCO crops."""

import ctypes
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
from PIL import Image

N = 378
F = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
intersect = ctypes.CDLL(str(Path("depth.dylib").absolute())).intersect
intersect.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
    F,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    F,
]


def decode(d):
    raw = pa.Codec("zstd").decompress(d["data"], d["nbytes"]) if d["z"] else d["data"]
    a = np.frombuffer(
        raw, "uint8" if d["q"] == "u8" or d["pack"] == "bits" else d["dtype"]
    )
    if d["pack"] == "bits":
        a = np.unpackbits(a)[: int(np.prod(d["shape"]))].astype(bool)
    return a.reshape(d["shape"])


def raster(tri, proj, values):
    vertices = np.ascontiguousarray(np.column_stack([proj, values]), dtype=np.float64)
    buf = np.full((N, N, 2), -1e9)
    intersect(len(tri), tri, vertices, N, N * N, None, buf)
    return buf[:, :, 0], buf[:, :, 1]


def frame(src, yaw, elev, roll, shift):
    mesh = src["mesh"]["fields"]
    verts, uv, texture = (decode(mesh[k]) for k in ["verts", "verts_uvs", "texture"])
    faces = decode(mesh["faces"]).astype(np.int32)
    assert np.array_equal(faces, decode(mesh["faces_uvs"]))
    kp = decode(src["obj_kpts3d"])[decode(src["obj_kpts3d_mask"])]
    a, e, r = np.deg2rad([yaw, elev, roll])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    toward = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    up = np.cross(toward, right)
    matrix = np.stack(
        [np.cos(r) * right + np.sin(r) * up, np.sin(r) * right - np.cos(r) * up, toward]
    )
    p = verts @ matrix.T
    scale = 310 / max(np.ptp(p[:, :2], axis=0))
    matrix *= scale
    t = np.r_[N / 2 + shift - (p[:, :2].max(0) + p[:, :2].min(0)) / 2 * scale, 0]
    proj = p * scale + t
    depth, u = raster(faces, proj, uv[:, 0])
    _, v = raster(faces, proj, uv[:, 1])
    hit = depth > -1e8
    rgb = np.full((N, N, 3), 255, np.uint8)
    tx = (
        np.rint((texture.shape[2] - 1) * u[hit])
        .astype(int)
        .clip(0, texture.shape[2] - 1)
    )
    ty = (
        np.rint((texture.shape[1] - 1) * v[hit])
        .astype(int)
        .clip(0, texture.shape[1] - 1)
    )
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = np.zeros_like(verts)
    for j in range(3):
        np.add.at(normal, faces[:, j], normals)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-8
    light = (toward + 0.6 * up - 0.4 * right) / 1.233
    _, shade = raster(faces, proj, 0.66 + 0.34 * abs(normal @ light))
    rgb[hit] = np.rint(texture[:, ty, tx].T * shade[hit, None]).astype(np.uint8)
    projected = kp @ matrix.T + t
    diag = float(np.linalg.norm(np.ptp(verts, axis=0)))
    visible = []
    for x, y, z in projected:
        j, k = round(y), round(x)
        patch = depth[j - 2 : j + 3, k - 2 : k + 3]
        visible.append(bool(np.min(abs(patch - z)) <= 0.02 * diag * scale))
    depth[~hit] = np.nan
    return Image.fromarray(rgb), {
        "depth": depth.astype(np.float32),
        "matrix": matrix,
        "t": t,
        "kp": kp,
        "pos": projected[:, :2],
        "visible": visible,
        "diag": diag,
    }


def photo(row):
    im = Image.open(Path("photos", row["filename"])).convert("RGB")
    x, y, x2, y2 = row["box"]["bbox"]
    w, h = x2 - x, y2 - y
    side = max(w, h) * 1.1
    origin = np.array([x + (w - side) / 2, y + (h - side) / 2])
    box = [*origin, *(origin + side)]
    tile = im.transform(
        (N, N),
        Image.Transform.EXTENT,
        box,
        resample=Image.Resampling.BICUBIC,
        fillcolor="white",
    )
    return tile, (np.array(row["target"]) - origin) * (N / side)


def main():
    src = pickle.loads(Path("house/teapot.pkl").read_bytes())
    rng = np.random.default_rng(571129)
    root = Path("images")
    root.mkdir(exist_ok=True)
    Path("geometry").mkdir(exist_ok=True)
    manifest = []
    for i, uid in enumerate(sorted(src)):
        phase = rng.uniform(0, 360)
        visible = []
        for j in range(24):
            yaw = phase + 15 * j
            img, g = frame(
                src[uid],
                yaw,
                rng.uniform(5, 25),
                rng.uniform(-8, 8),
                rng.uniform(-14, 14, size=2),
            )
            code = f"m{i}v{j:02}"
            img.save(root / (code + ".png"))
            np.savez_compressed("geometry/" + code + ".npz", **g)
            visible.append(g["visible"][5])
            manifest.append(
                {
                    "id": code,
                    "asset": uid,
                    "category": "mesh",
                    "length": 310,
                    "xy": g["pos"][5].tolist(),
                    "visible": g["visible"][5],
                }
            )
        print(
            uid,
            sum(visible),
            sum(a and b for a, b in zip(visible, visible[4:] + visible[:4])),
        )
    for r in json.loads(Path("soco.json").read_text()):
        tile, xy = photo(r)
        tile.save(root / (r["id"] + ".png"))
        manifest.append(
            {
                "id": r["id"],
                "category": r["category"],
                "length": N / 1.1,
                "xy": xy.tolist(),
                "visible": True,
            }
        )
    for r in manifest:
        r["sha256"] = hashlib.sha256(
            (root / (r["id"] + ".png")).read_bytes()
        ).hexdigest()
    Path("manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    main()
