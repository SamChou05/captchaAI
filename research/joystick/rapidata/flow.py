"""Low-resolution optical flow from the complete clips rated by Rapidata viewers."""

import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.cwd() / "ranking"
cv2.setNumThreads(1)
W, H = 144, 80
yy, xx = np.mgrid[4 : H - 4 : 3, 4 : W - 4 : 3]
x = ((xx.ravel() - W / 2) / (W / 2)).astype(np.float32)
y = ((yy.ravel() - H / 2) / (W / 2)).astype(np.float32)
one = np.ones_like(x)
zero = np.zeros_like(x)
p = np.stack
proto = {
    "left": p([one, zero], 1),
    "turn_left": p([1 + x * x, x * y], 1),
    "forward": p([x, y], 1),
    "tilt_up": p([x * y, 1 + y * y], 1),
}
for name, inv in [
    ("left", "right"),
    ("turn_left", "turn_right"),
    ("forward", "backward"),
    ("tilt_up", "tilt_down"),
]:
    proto[inv] = -proto[name]
basis = p([one, x, y, x * x, x * y, y * y], 1)
inverse = np.linalg.pinv(basis)


def calc(clip):
    path = Path(clip["path"])
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            f"fps=4,scale={W}:{H}:flags=area",
            "-threads",
            "1",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, H, W)
    assert len(frames) > 4
    field = proto[clip["action"]]
    fmag = np.linalg.norm(field, axis=1)
    vals = []
    for a, b in itertools.pairwise(frames):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 17, 3, 5, 1.2, 0)[
            yy, xx
        ].reshape(-1, 2)
        mag = np.linalg.norm(flow, axis=1)
        prod = (flow * field).sum(1)
        cosine = prod / (fmag * mag + 0.03)
        amp = prod.mean() / np.mean(fmag * fmag)
        residual = np.linalg.norm(flow - amp * field, axis=1).mean()
        coeff = inverse @ flow
        reprojection = np.linalg.norm(flow - basis @ coeff, axis=1).mean()
        screen = (
            1 if clip["action"] in ["left", "turn_left", "forward", "tilt_up"] else -1
        )
        vals.append(
            [
                mag.mean(),
                mag.std(),
                cosine.mean(),
                (cosine > 0.5).mean(),
                amp,
                residual,
                residual / (mag.mean() + 0.1),
                reprojection,
                np.abs(b.astype(float) - a).mean(),
                *(coeff.ravel() * screen),
            ]
        )
    seq = np.asarray(vals)
    return {
        "id": clip["id"],
        "n_frames": len(frames),
        "x": np.r_[seq.mean(0), seq.std(0)].tolist(),
    }


if __name__ == "__main__":
    out = ROOT / "flow.jsonl"
    clips = json.loads((ROOT / "clips.json").read_text())
    with (
        ThreadPoolExecutor(max_workers=3) as ex,
        out.with_suffix(".part").open("w") as file,
    ):
        for value in ex.map(calc, clips):
            file.write(json.dumps(value) + "\n")
    out.with_suffix(".part").replace(out)
