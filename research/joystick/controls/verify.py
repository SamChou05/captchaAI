"""Audit encoded controls against exact depth-reprojected scenes."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import (
    ACTIONS,
    FPS,
    FRAMES,
    commands,
    compile_renderer,
    frame_depth,
    ident,
    write,
)
from scenes import SCENES


def check(ok, why):
    if not ok:
        raise ValueError(why)


def endpoints(path):
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    stream = info["streams"][0]
    check(
        len(info["streams"]) == 1
        and stream["codec_name"] == "h264"
        and stream["pix_fmt"] == "yuv420p",
        path,
    )
    check(
        (stream["width"], stream["height"]) == (384, 216)
        and stream["r_frame_rate"] == f"{FPS}/1",
        path,
    )
    check(
        int(stream["nb_frames"]) == FRAMES
        and abs(float(stream["duration"]) - FRAMES / FPS) < 1e-5,
        path,
    )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((FRAMES, 216, 384, 3))
    check(not np.array_equal(frames[0], frames[-1]), path)
    return frames[0].copy(), frames[-1].copy()


def warp(inverse, command):
    """Project each initial pixel to the final pose, using its true inverse depth."""
    yp, xp = np.mgrid[:432, :768]
    x = (xp + 0.5 - 384) / 600
    y = (216 - yp - 0.5) / 600
    sx, sz, yaw, pitch = command
    vx = x - sx * inverse
    vz = 1 - sz * inverse
    x1 = math.cos(yaw) * vx - math.sin(yaw) * vz
    z1 = math.sin(yaw) * vx + math.cos(yaw) * vz
    y2 = math.cos(pitch) * y - math.sin(pitch) * z1
    z2 = math.sin(pitch) * y + math.cos(pitch) * z1
    dx = (x1 / z2 - x) * 300
    dy = (y - y2 / z2) * 300
    return dx, dy, (xp + 0.5 + dx * 2, yp + 0.5 + dy * 2, inverse / z2)


def correspondence(points, final_depth):
    # Use a subset of rays, rejecting positions outside the new frame or now occluded.
    u, v, z = [a[1::4, 1::4] for a in points]
    xp, yp = u.astype(int), v.astype(int)
    good = (u >= 0) & (u < 768) & (v >= 0) & (v < 432) & (z > 0)
    good[good] = np.abs(final_depth[yp[good], xp[good]] - z[good]) < 0.01 * z[good]
    source = np.nonzero(good)
    return (source[0] * 2, source[1] * 2), (yp[good] // 2, xp[good] // 2)


def inspect_scene(name, groups, out, exe, temp, poses):
    scene = SCENES[name]()
    path = temp / "scene.txt"
    scene.save(path)
    depth = frame_depth(exe, path, scene.height, (0, 0, 0, 0))
    cmds = commands(depth)
    check(cmds == poses[name]["commands"], name)
    check(set(groups) == set(ACTIONS), name)

    def read(action):
        return endpoints(out / groups[action])

    with ThreadPoolExecutor(max_workers=3) as pool:
        movies = dict(zip(ACTIONS, pool.map(read, ACTIONS)))
    first = movies["left"][0]
    check(
        all(np.array_equal(first, start) for start, end in movies.values()),
        "Opening-frame mismatch",
    )
    maps = {}
    stats = {}
    flows = {}
    xp, yp = np.meshgrid(np.arange(768) - 383.5, np.arange(432) - 215.5)
    for a, cmd in cmds.items():
        dx, dy, points = warp(depth, cmd)
        enddepth = frame_depth(exe, path, scene.height, cmd)
        maps[a] = correspondence(points, enddepth)
        stats[a] = [
            float(dx.mean()),
            float(dy.mean()),
            float((dx * xp + dy * yp).mean()),
        ]
        if a in ("right", "turn_right"):
            flows[a] = np.stack((dx, dy))
    check(
        stats["left"][0] > 0 > stats["right"][0]
        and stats["turn_left"][0] > 0 > stats["turn_right"][0],
        name,
    )
    check(stats["tilt_up"][1] > 0 > stats["tilt_down"][1], name)
    check(stats["forward"][2] > 0 > stats["backward"][2], name)
    mismatch = max(abs(stats[a][0] - stats["turn_" + a][0]) for a in ("left", "right"))
    check(mismatch < 1e-6, "Horizontal mean mismatch")
    # Independent association test on decoded pixels. A known geometry warp
    # predicts the endpoint of an action without relying on the manifest label.
    errors = {}
    for action, (_, last) in movies.items():
        costs = {}
        for hypothesis, (begin, end) in maps.items():
            diff = first[begin].astype(np.float32) - last[end].astype(np.float32)
            costs[hypothesis] = float(np.abs(diff).mean())
        winner = min(costs, key=costs.get)
        check(winner == action, f"{name}: {action} best fit {winner}")
        errors[action] = [
            costs[winner],
            min(v for k, v in costs.items() if k != action),
        ]
    difference = flows["right"] - flows["turn_right"]
    return first, {
        "start_rgb_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        "mean_rightward_motion_px": stats["left"][0],
        "max_mean_mismatch_px": mismatch,
        "strafe_turn_rms_difference_px": float(
            np.sqrt((difference**2).sum(axis=0).mean())
        ),
        "relative_inverse_depth_sd": float(depth.std() / depth.mean()),
        "start_rays_hitting_geometry": float((depth > 0).mean()),
        "endpoint_rgb_mae_correct_then_runner_up": errors,
    }


def overview(first_frames, out):
    sheet = Image.new("RGB", (768, 242 * ((len(first_frames) + 1) // 2)), "#fff5e4")
    drawer = ImageDraw.Draw(sheet)
    for i, (key, frame) in enumerate(first_frames.items()):
        x, y = i % 2 * 384, i // 2 * 242
        sheet.paste(Image.fromarray(frame), (x, y))
        drawer.text(
            (x + 10, y + 221),
            key.replace("_", " ").title(),
            fill="#483b42",
            font_size=15,
        )
    sheet.save(out / "scene-index.png")


def main(out):
    rows = json.loads((out / "manifest.json").read_text())
    poses = json.loads((out / "poses.json").read_text())
    paths = {r["path"] for r in rows}
    check(len(paths) == len(rows) == len(ACTIONS) * len(SCENES), "Bad item count")
    check({p.name for p in out.glob("*.mp4")} == paths, "Unlisted clips")
    groups = {n: {} for n in SCENES}
    for row in rows:
        check(set(row) == {"id", "path", "kind", "action", "scene"}, "Schema")
        key = ident(row["scene"], row["action"])
        check(
            row["kind"] == "reference"
            and row["id"] == key
            and row["path"] == key + ".mp4",
            "Bad entry",
        )
        groups[row["scene"]][row["action"]] = row["path"]
    audits = {}
    frames = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        exe = compile_renderer(tmp)
        for name, files in groups.items():
            frames[name], audits[name] = inspect_scene(
                name, files, out, exe, Path(tmp), poses
            )
    check(
        len({v["start_rgb_sha256"] for v in audits.values()}) == len(SCENES),
        "Repeated scenes",
    )
    overview(frames, out)
    checksums = {
        p: hashlib.sha256((out / p).read_bytes()).hexdigest() for p in sorted(paths)
    }
    write(
        out / "verification.json",
        {
            "decoded": len(rows),
            "frames_per_clip": FRAMES,
            "matched_geometry": len(rows),
            "scenes": audits,
            "sha256": checksums,
        },
    )
    print(
        f"{len(rows)} clips decoded, {len(SCENES)} matched groups, all endpoint warps verified."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    main(p.parse_args().directory.resolve())
