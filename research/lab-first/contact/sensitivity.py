"""Stress test translational recovery under hypothetical radial tap error."""

import numpy as np

from compare import inputs, report, save


def run():
    d = inputs()
    angles = np.arange(64) * np.pi / 32
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    truth = d["y"][:, 1]
    grid = d["object"][:, 1]
    shift = d["y"][:, 0] + d["identity"][:, 1] - d["identity"][:, 0]
    errors = {"grid": np.linalg.norm(grid - truth, axis=-1)}
    for radius in [0.0, 0.005, 0.01, 0.02, 0.05]:
        estimate = shift + radius * unit[:, None, :]
        errors[str(radius)] = np.linalg.norm(estimate - truth, axis=-1)
    return report(d["video"], errors, [(s, "grid") for s in errors if s != "grid"])


if __name__ == "__main__":
    r = run()
    save("sensitivity.json", r)
    print({k: v["pck01"] for k, v in r["scores"].items()})
