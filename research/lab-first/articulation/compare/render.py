"""Visualize generated joint ranges and record automatic geometric and dynamic diagnostics."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image


def model(folder):
    xml = ET.parse(folder / "prepared.urdf")
    tag = ET.SubElement(xml.getroot(), "mujoco")
    ET.SubElement(
        tag,
        "compiler",
        discardvisual="false",
        strippath="false",
        fusestatic="false",
        balanceinertia="true",
        boundmass="0.000001",
        boundinertia="0.000000001",
    )
    # MuJoCo merges collision and visual names into a shared namespace.
    for prefix in ("visual", "collision"):
        for i, node in enumerate(xml.iter(prefix)):
            node.set("name", prefix + str(i))
    path = folder / "inspect.urdf"
    xml.write(path)
    m = mj.MjModel.from_xml_path(str(path))
    assert m.nq == m.njnt and m.njnt > 0
    return m


def bounds(m, d, visible):
    local = m.geom_aabb[visible]
    R = d.geom_xmat[visible].reshape(-1, 3, 3)
    center = d.geom_xpos[visible] + np.einsum("nij,nj->ni", R, local[:, :3])
    half = np.einsum("nij,nj->ni", np.abs(R), local[:, 3:])
    return (center - half).min(axis=0), (center + half).max(axis=0)


def positions(m):
    lo, hi = m.jnt_range.T.copy()
    free = ~m.jnt_limited.astype(bool)
    hi[free] = np.pi
    # Start at the legal posture nearest zero and move toward the farther limit.
    start = np.clip(np.zeros(m.njnt), lo, hi)
    end = np.where(abs(hi - start) >= abs(lo - start), hi, lo)
    return start, end, lo, hi


def set_pose(m, d, q):
    d.qpos[:] = q
    mj.mj_forward(m, d)


def sweep(m, d):
    start, end, lo, hi = positions(m)
    poses = list(np.linspace(start, end, 9))
    if m.njnt > 1:
        for j in range(m.njnt):
            for val in np.linspace(lo[j], hi[j], 5):
                q = start.copy()
                q[j] = val
                poses.append(q)
    visible = m.geom_group == 1
    # Unlike the default simulator, explicitly check collisions between adjacent bodies.
    flags = m.opt.disableflags
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_FILTERPARENT
    dep = []
    nums = []
    corners = []
    motion = []
    gaps = []
    parents = []
    for body in m.jnt_bodyid:
        ia = np.where((m.geom_bodyid == body) & (m.geom_group == 0))[0]
        ib = np.where((m.geom_bodyid == m.body_parentid[body]) & (m.geom_group == 0))[0]
        if len(ia) * len(ib):
            parents.append((ia, ib))
    for i, q in enumerate(poses):
        set_pose(m, d, q)
        if i == 0:
            rest = d.geom_xpos[visible].copy()
        corners.extend(bounds(m, d, visible))
        motion.append(np.linalg.norm(d.geom_xpos[visible] - rest, axis=1).max())
        dep.append(max(0.0, -d.contact.dist.min()) if d.ncon else 0.0)
        nums.append(d.ncon)
        if i in (0, 4, 8):
            for a, b in parents:
                # Geometric separation of parent and child collision primitives.
                nearest = 1e6
                for u in a:
                    for v in b:
                        nearest = min(
                            nearest, mj.mj_geomDistance(m, d, int(u), int(v), nearest, None)
                        )
                        if nearest <= 0:
                            break
                    if nearest <= 0:
                        break
                gaps.append(max(0.0, nearest))
    m.opt.disableflags = flags
    low = np.min(corners, axis=0)
    high = np.max(corners, axis=0)
    diagonal = float(np.linalg.norm(high - low))
    assert diagonal > 0
    span = np.maximum(hi - lo, 1e-6)
    drift = []
    for initial in (start, (lo + hi) / 2):
        mj.mj_resetData(m, d)
        set_pose(m, d, initial)
        mj.mj_step(m, d, nstep=250)
        drift.append(float(np.max(abs(d.qpos - initial) / span)))
    scaled = span.copy()
    slide = m.jnt_type == mj.mjtJoint.mjJNT_SLIDE
    scaled[slide] /= diagonal
    result = {
        "joints": m.njnt,
        "visuals": int(visible.sum()),
        "meshes": m.nmesh,
        "faces": m.nmeshface,
        "scale": diagonal,
        "limits_min": float(scaled.min()),
        "limits_max": float(scaled.max()),
        "depth_max": max(dep) / diagonal,
        "depth_at_rest": dep[0] / diagonal,
        "depth_mean": float(np.mean(dep)) / diagonal,
        "contact_max": max(nums),
        "adjacent_gap": max(gaps, default=0) / diagonal,
        "range_motion": max(motion) / diagonal,
        "drift_rest": drift[0],
        "drift_mid": drift[1],
    }
    return result, (low + high) / 2, diagonal


def render(folder):
    m = model(folder)
    d = mj.MjData(m)
    features, center, scale = sweep(m, d)
    start, end, _, _ = positions(m)
    camera = mj.MjvCamera()
    camera.lookat[:] = center
    camera.elevation = -20
    camera.distance = scale * 1.28
    option = mj.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[1] = 1
    m.vis.headlight.ambient[:] = 0.5
    m.vis.headlight.diffuse[:] = 0.7
    size = 224
    panel = Image.new("RGB", (size * 3, size * 2), "white")
    with mj.Renderer(m, height=size, width=size) as renderer:
        for i, azimuth in enumerate((50, 230)):
            camera.azimuth = azimuth
            for j, q in enumerate(np.linspace(start, end, 3)):
                set_pose(m, d, q)
                renderer.update_scene(d, camera=camera, scene_option=option)
                pixels = renderer.render()
                # Background is black in the offscreen renderer.
                pixels[(pixels == 0).all(axis=-1)] = 230
                panel.paste(Image.fromarray(pixels), (j * size, i * size))
    panel.save(folder / "sweep.png")
    return features


def main():
    for file in sorted(Path("records").glob("*/prepared.urdf")):
        folder = file.parent
        report = folder / "measure.json"
        if report.exists():
            continue
        result = render(folder)
        report.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
