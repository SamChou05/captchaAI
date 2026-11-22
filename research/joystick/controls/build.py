"""Render one balanced clip set per static scene."""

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scenes import SCENES

FRAMES = 32
FPS = 20
ACTIONS = [
    "left",
    "right",
    "turn_left",
    "turn_right",
    "forward",
    "backward",
    "tilt_up",
    "tilt_down",
]


def frame_depth(exe, path, height, command):
    raw = subprocess.check_output(
        [str(exe), str(path), str(height), *map(str, command), "0"]
    )
    return np.frombuffer(raw, dtype=np.float64).reshape((432, 768))


def commands(inv):
    angle = math.radians(6)
    x = (np.arange(768) + 0.5 - 384) / 600
    # Mean endpoint displacement of initially visible scene points under yaw.
    # Equate that with a pure translation f*dx/Z, without considering visibility changes.
    yaw_flow = math.tan(angle) * (1 + x * x) / (1 + x * math.tan(angle))
    lateral = yaw_flow.mean() / inv.mean()
    forward = min(1.25, 0.205 / inv.mean())
    return {
        "left": [-lateral, 0, 0, 0],
        "right": [lateral, 0, 0, 0],
        "turn_left": [0, 0, -angle, 0],
        "turn_right": [0, 0, angle, 0],
        "forward": [0, forward, 0, 0],
        "backward": [0, -forward, 0, 0],
        "tilt_up": [0, 0, 0, angle],
        "tilt_down": [0, 0, 0, -angle],
    }


def ident(name, action):
    return (
        "ref_"
        + hashlib.sha256(f"joystick-v1:{name}:{action}".encode()).hexdigest()[:12]
    )


def encode(exe, mesh, height, cmd, path):
    args = [str(exe), str(mesh), str(height), *map(str, cmd), str(FRAMES)]
    buf = subprocess.check_output(args)
    if len(buf) != FRAMES * 384 * 216 * 3:
        raise ValueError("Truncated raw video")
    tmp = path.with_suffix(".pending.mp4")
    ff = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        "384x216",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-qp",
        "17",
        "-tune",
        "zerolatency",
        "-preset",
        "fast",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    subprocess.run(ff, input=buf, check=True)
    tmp.replace(path)


def write(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def compile_renderer(tmp):
    exe = Path(tmp) / "render"
    subprocess.run(
        ["clang++", "-std=c++17", "-O3", str(HERE / "render.cpp"), "-o", str(exe)],
        check=True,
    )
    return exe


def build_scene(name, factory, exe, tmp, out):
    scene = factory()
    mesh = Path(tmp) / "scene.txt"
    scene.save(mesh)
    inv = frame_depth(exe, mesh, scene.height, (0, 0, 0, 0))
    pose = commands(inv)

    def clip(action):
        id = ident(name, action)
        path = id + ".mp4"
        encode(exe, mesh, scene.height, pose[action], out / path)
        return {
            "id": id,
            "path": path,
            "action": action,
            "scene": name,
            "kind": "reference",
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        items = list(pool.map(clip, ACTIONS))
    return items, {
        "y": scene.height,
        "commands": pose,
        "mean_inverse_depth": float(inv.mean()),
        "sd_inverse_depth": float(inv.std()),
        "triangles": len(scene.tri),
    }


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    manifest = []
    poses = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        exe = compile_renderer(tmp)
        for name, factory in SCENES.items():
            items, poses[name] = build_scene(name, factory, exe, tmp, out)
            manifest.extend(items)
            print(name, flush=True)
    write(out / "poses.json", poses)
    write(out / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    build(p.parse_args().directory.resolve())
