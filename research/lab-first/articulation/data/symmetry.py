"""Measure reflection ambiguity of closed public meshes with no strong hinge-side cue."""

import json
import struct

import numpy as np
import trimesh

from fetch import WORK, readjson
from geometry import local_transform


def meshes(row):
    raw = (WORK / "models" / row["asset"] / "model.glb").read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    assert raw[16:20] == b"JSON" and raw[24 + size : 27 + size] == b"BIN"
    model = json.loads(raw[20 : 20 + size])
    binary = memoryview(raw)[28 + size :]
    graph = model.get("extras", {}).get("flattened_graph", {})
    moving = {row["pid"]}
    for _ in range(len(graph)):
        moving.update(int(k) for k, v in graph.items() if v.get("parent") in moving)

    def accessor(i):
        acc = model["accessors"][i]
        view = model["bufferViews"][acc["bufferView"]]
        dtype = np.dtype({5126: "<f4", 5121: "u1", 5123: "<u2", 5125: "<u4"}[acc["componentType"]])
        dim = {"VEC3": 3, "SCALAR": 1}[acc["type"]]
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", dtype.itemsize * dim)
        return np.ndarray(
            shape=(acc["count"], dim),
            dtype=dtype,
            buffer=binary,
            offset=offset,
            strides=(stride, dtype.itemsize),
        )

    parts = {"leaf": [], "moving": [], "fixed": []}

    def visit(i, mat, pid):
        node = model["nodes"][i]
        mat = mat @ local_transform(node)
        pid = node.get("extras", {}).get("id", pid)
        if "mesh" in node:
            for p in model["meshes"][node["mesh"]]["primitives"]:
                xyz = accessor(p["attributes"]["POSITION"]).astype(float) @ mat[:3, :3].T + mat[:3, 3]
                tri = accessor(p["indices"]) if "indices" in p else np.arange(len(xyz))
                obj = trimesh.Trimesh(xyz, tri.reshape(-1, 3), process=False)
                parts["moving" if pid in moving else "fixed"].append(obj)
                if pid == row["pid"]:
                    parts["leaf"].append(obj)
        for j in node.get("children", []):
            visit(j, mat, pid)

    for i in model["scenes"][0]["nodes"]:
        visit(i, np.eye(4), None)
    return {k: trimesh.util.concatenate(v) for k, v in parts.items()}


def reflected_distances(mesh, x, axis, width):
    # Sample by area to capture faces, and include unique vertices to catch
    # small modeled details. Query the exact triangle surface with an R-tree.
    sampled, _ = trimesh.sample.sample_surface(mesh, 2048, seed=47)
    vertices = np.unique(mesh.vertices, axis=0)
    if len(vertices) > 4096:
        vertices = vertices[np.random.default_rng(47).choice(len(vertices), 4096, False)]
    pts = np.vstack([sampled, vertices])
    pts[:, axis] = 2 * x - pts[:, axis]
    values = []
    for i in range(0, len(pts), 128):
        _, dist, _ = trimesh.proximity.closest_point(mesh, pts[i : i + 128])
        values.extend(dist / width)
    assert np.isfinite(values).all()
    return dict(
        area_q95=float(np.quantile(values[:2048], 0.95)),
        sampled_max=float(max(values)),
        vertices_tested=len(vertices),
        triangles=len(mesh.faces),
    )


def main():
    out = {}
    for row in readjson(WORK / "hinges.json"):
        if row["cause"] != "default":
            continue
        axis = row["axis_dim"]
        section = {}
        for name, mesh in meshes(row).items():
            section[name] = reflected_distances(mesh, row["center"][axis], axis, row["width"])
        out[row["id"]] = section
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
