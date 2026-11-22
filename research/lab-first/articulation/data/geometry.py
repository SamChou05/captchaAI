"""Reconstruct hinge candidates from static segmented part bounds."""

import itertools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fetch import WORK, digest, readjson, write

UP = np.array([0.0, 1.0, 0.0])
SWING = np.pi / 4
THRESHOLD = 0.1


def local_transform(node):
    if "matrix" in node:
        return np.array(node["matrix"]).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix() @ np.diag(
        node.get("scale", [1, 1, 1])
    )
    m[:3, 3] = node.get("translation", 0)
    return m


def boxes(model):
    # XY locations are always derived from static geometry. Read the part ID (extras.id) from
    # the owning scene node, inheriting it for generated sub-meshes.
    by = defaultdict(list)

    def visit(i, transform, pid):
        obj = model["nodes"][i]
        transform = transform @ local_transform(obj)
        pid = obj.get("extras", {}).get("id", pid)
        if "mesh" in obj and pid is not None:
            for p in model["meshes"][obj["mesh"]]["primitives"]:
                xyz = model["accessors"][p["attributes"]["POSITION"]]
                corners = np.array(list(itertools.product(*zip(xyz["min"], xyz["max"]))))
                by[int(pid)].extend(corners @ transform[:3, :3].T + transform[:3, 3])
        for child in obj.get("children", []):
            visit(child, transform, pid)

    for i in model["scenes"][0]["nodes"]:
        visit(i, np.eye(4), None)
    return {int(k): np.array([np.min(v, 0), np.max(v, 0)]) for k, v in by.items()}


def candidates(pid, part_boxes, labels):
    low, high = part_boxes[pid]
    span = high - low
    center = (low + high) / 2
    axis = 0 if span[0] > span[2] else 2
    other = 2 - axis
    width = span[axis]
    body = np.concatenate(list(part_boxes.values()))
    midbody = (body.min(0) + body.max(0)) / 2
    outer = (center[axis] - midbody[axis]) / width
    outdir = np.zeros(3)
    outdir[other] = 1 if center[other] >= midbody[other] else -1
    proposed = []
    for edge in (low[axis], high[axis]):
        pivot = center.copy()
        pivot[axis] = edge
        sign = int(np.sign(np.dot(np.cross(UP, center - pivot), outdir)))
        proposed.append(dict(pivot=pivot.tolist(), rotation=sign * SWING))
    handle = []
    hinge = []
    for h, box in part_boxes.items():
        tag = labels.get(h, "")
        if tag not in ("handle", "handle_mount", "knob", "hinge"):
            continue
        pos = box.mean(0)
        if np.linalg.norm(np.maximum(0, np.maximum(low - pos, pos - high))) > 0.22 * width:
            continue
        offset = (pos[axis] - center[axis]) / width
        if abs(offset) > 0.54:
            continue
        (hinge if tag == "hinge" else handle).append(offset)
    cue = float(np.mean(handle)) if handle else 0.0
    attached = float(np.mean(hinge)) if hinge else 0.0
    # A vertical door usually turns on the edge opposite the handle.
    # For paired doors a centered or missing handle suggests the outer edge.
    outer_pred = int(outer > 0.03)
    if abs(attached) > 0.09:
        choice, cause = int(attached > 0), "hinge"
    elif abs(cue) > 0.09:
        choice, cause = int(cue < 0), "handle"
    else:
        choice, cause = outer_pred, "outer" if abs(outer) > 0.03 else "default"
    return dict(
        poses=proposed,
        width=width,
        outward=outdir.tolist(),
        axis_dim=axis,
        center=center.tolist(),
        outer_offset=outer,
        handle_offset=cue,
        hinge_offset=attached,
        handle_count=len(handle),
        outer_pred=outer_pred,
        pred=choice,
        cause=cause,
    )


def check_reference(proposal, joint):
    axis = np.asarray(joint["axis"], float)
    axis = axis / np.linalg.norm(axis)
    orig = np.array(joint["origin"])
    distance = []
    in_range = []
    for candidate in proposal["poses"]:
        delta = np.array(candidate["pivot"]) - orig
        distance.append(np.linalg.norm(delta - axis * np.dot(axis, delta)) / proposal["width"])
        angle = candidate["rotation"] * np.sign(axis[1])
        in_range.append(bool(joint["rangeMin"] - 1e-5 <= angle <= joint["rangeMax"] + 1e-5))
    gold = int(np.argmin(distance))
    return dict(
        key=gold,
        reference_error=distance,
        range_valid=in_range,
        candidate_valid=bool(distance[gold] <= THRESHOLD and in_range[gold]),
    )


def assets():
    for src in sorted((WORK / "models").glob("*/asset.json")):
        row = readjson(src)
        row["local_dir"] = str(src.parent)
        row["mesh_available"] = (src.parent / "model.glb").exists()
        yield row


def main():
    models = list(assets())
    counts = Counter()
    outcomes = []
    chosen = []
    for r in models:
        names = {p["pid"]: p["label"] for p in r["parts"]}
        bounds = boxes(readjson(Path(r["local_dir"]) / "gltf.json"))
        examples = []
        for j in r["joints"]:
            pid = j["pid"]
            if names[pid] in ["door", "drawer", "lid"]:
                counts[f"{names[pid]}_{j['type']}"] += 1
            if names[pid] != "door" or j["type"] != "revolute":
                continue
            vector = np.array(j["axis"])
            if abs(vector[1]) / np.linalg.norm(vector) < np.cos(np.pi / 12):
                counts["non_vertical"] += 1
                continue
            if pid not in bounds:
                counts["no_bounds"] += 1
                continue
            proposal = candidates(pid, bounds, names)
            item = dict(
                id=r["id"] + "p" + str(pid),
                asset=r["id"],
                pid=pid,
                category=r["key"].split("/")[0],
                source=r["key"].split("/")[1],
                **proposal,
                **check_reference(proposal, j),
            )
            examples.append(item)
        outcomes.extend(examples)
        if examples and r["mesh_available"]:
            chosen.extend(examples)
    write(WORK / "hinges.json", outcomes)
    write(WORK / "counts.json", counts)
    # Renderer gets only both geometric hypotheses. No approved parameters.
    render = []
    for x in chosen:
        poses = x["poses"].copy()
        reverse = int(digest(x["id"].encode()), 16) % 2
        if reverse:
            poses.reverse()
        render.append(dict(id=x["id"], asset=x["asset"], pid=x["pid"], outward=x["outward"], poses=poses))
    write(WORK / "jobs.json", render)
    write(Path("assets.json"), models)
    print("assets", len(models), "hinges", len(outcomes), "renderable", len(chosen))
    print(counts)
    print(
        "keys matching single choice",
        sum(t["pred"] == t["key"] for t in outcomes),
        "valid",
        sum(t["candidate_valid"] for t in outcomes),
    )


if __name__ == "__main__":
    main()
