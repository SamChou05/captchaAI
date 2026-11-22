"""Flow magnitude for the illustrative phase warps, relative to original motion."""

import json

import numpy as np

from estimate import motion
from jump_model import ROOT, decode, warp


def main():
    ref = decode()[0.5, 0.5]
    values = np.load(ROOT / "jump_ratings.npz")["grid"]
    rgb = []
    for u in values:
        for d in values:
            f = warp(ref, u, d)
            n = 66 - len(f)
            f = np.pad(f, ((n // 2, n - n // 2), (0, 0), (0, 0)), mode="edge")
            rgb.append(motion(np.repeat(f[..., None], 3, axis=3), 30))
    (ROOT / "jump_flow.json").write_text(json.dumps(rgb, indent=2) + "\n")


if __name__ == "__main__":
    main()
