"""Sample mesh-only landmark candidates and compute agreement with human point sets."""

import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

SHA = "406e394f30040d8118bdcf188f239b6731874ca8a395ad8103ddee13e1820a08"
N = 512


def mesh(z, index):
    data = z.read(f"SchellingData/Meshes/{index}.off")
    header, counts, body = data.split(b"\n", 2)
    assert header.strip() == b"OFF"
    n, m, _ = map(int, counts.split())
    arr = np.fromstring(body, sep=" ")
    v = arr[: 3 * n].reshape(n, 3)
    f = arr[3 * n :].astype(int).reshape(m, 4)
    assert np.all(f[:, 0] == 3)
    return v, f[:, 1:]


def surface(v, faces, rng):
    a, b, c = v[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    j = rng.choice(len(areas), 4096, p=areas / areas.sum())
    u, w = rng.random((2, 4096, 1))
    s = np.sqrt(u)
    return (1 - s) * a[j] + s * ((1 - w) * b[j] + w * c[j]), areas.sum()


def farthest(v, rng):
    points = v[rng.choice(len(v), min(2048, len(v)), replace=False)]
    out = []
    best = np.inf
    current = points[0]
    for _ in range(N):
        out.append(current)
        best = np.minimum(best, ((points - current) ** 2).sum(1))
        current = points[np.argmax(best)]
    return np.asarray(out)


def descriptors(surface_points, candidates):
    center = surface_points.mean(0)
    p = candidates - center
    eigen, axes = np.linalg.eigh(np.cov(surface_points.T))
    xyz = np.abs(p @ axes)
    scale = np.sqrt(np.maximum(eigen, 1e-9))
    features = [np.linalg.norm(p, axis=1), *xyz.T, *(xyz / scale).T]
    features.extend(np.full(N, s) for s in scale)
    distances, indices = cKDTree(surface_points).query(candidates, k=256)
    for k in (16, 64, 256):
        local = surface_points[indices[:, :k]] - candidates[:, None]
        r = distances[:, k - 1].clip(1e-9)
        shift = local.mean(1)
        centered = local - shift[:, None]
        scatter = centered.transpose(0, 2, 1) @ centered / k
        vals = np.linalg.eigvalsh(scatter)
        normalized = vals / vals.sum(1, keepdims=True).clip(1e-16)
        features.extend([r, np.linalg.norm(shift, axis=1) / r, *normalized.T])
    return np.stack(features, axis=1).astype("float32")


def init(source):
    global archive, records
    archive = ZipFile(source)
    records = {i: [] for i in range(1, 401)}
    for name in sorted(archive.namelist()):
        if m := re.fullmatch(r"SchellingData/RawData/(\d+)_\d+\.pid", name):
            records[int(m[1])].append(name)


def process(i):
    rng = np.random.default_rng(5172 + i)
    vertices, faces = mesh(archive, i)
    points, area = surface(vertices, faces, rng)
    candidates = farthest(vertices, rng)
    chosen = [vertices[np.array(archive.read(f).split(), int)] for f in records[i]]
    inputs = np.full((2, 30, N), np.nan, dtype="float32")
    for j, vote in enumerate(chosen):
        inputs[0, j] = np.linalg.norm(candidates - vote[0], axis=1)
        inputs[1, j] = cKDTree(vote).query(candidates)[0]
    return descriptors(points, candidates), candidates, inputs, len(chosen), area


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == SHA
    with ProcessPoolExecutor(3, initializer=init, initargs=(args.source,)) as pool:
        data = list(pool.map(process, range(1, 401), chunksize=4))
    x, v, d, n, area = map(np.array, zip(*data))
    print(x.shape, d.shape, n.sum(), area.min(), area.max())
    assert np.isfinite(x).all() and n.sum() == 9965
    np.savez(args.cache, features=x, candidates=v, distances=d, n=n, area=area)


if __name__ == "__main__":
    main()
