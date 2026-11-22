"""Check archived roles, then reproduce both studies in a temporary directory."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def check():
    src = ROOT / "menus"
    a = np.load(src / "inputs.npz")
    assert np.array_equal(np.bincount(a["part"]), [450, 150, 525])
    assert len(set(a["ids"])) == 1125
    r = np.load(src / "responses.npz")
    people = [set(r["who"][r["panel"] == j]) for j in range(3)]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])
    cells = (
        r["item"].astype(int) * 4 + np.searchsorted([1, 2, 4, 8], r["width"])
    ) * 3 + r["panel"]
    grid = np.bincount(cells, minlength=1125 * 4 * 3).reshape(1125, 4, 3)
    assert np.all(grid[:, :, :2] == 1) and np.min(grid[:, :, 2]) >= 3
    w = np.load(ROOT / "wildlife/data.npz")
    assert w["answer"].shape == (80, 198)
    assert w["condition"].shape == (80, 4)
    assert len(set(w["source_row"])) == 80
    for j in range(4):
        assert np.all(np.bincount(w["condition"][:, j]) == 20)
    for k in range(3):
        assert np.min(np.bincount(w["form"][w["partition"] != k])) >= 32


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            same(v, b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, (float, int)):
        assert np.isclose(a, b, atol=1e-6, rtol=1e-6), (a, b)
    else:
        assert a == b


def run():
    config = {
        "menus": (
            [
                "priors.py",
                "train.py",
                "run.py dev",
                "run.py test",
                "performance.py",
                "risk.py",
                "sampled.py",
            ],
            ["dev", "test", "draws", "profile", "risk", "sampled"],
        ),
        "wildlife": (
            ["run.py", "simple.py", "magnitude.py", "curve.py"],
            ["results", "simple", "magnitude", "curve"],
        ),
    }
    env = os.environ.copy()
    env.update(
        PYTHONPATH=".",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory() as root:
        for name, (commands, outputs) in config.items():
            src = ROOT / name
            dst = Path(root) / name
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
            for command in commands:
                subprocess.run(
                    [sys.executable, *command.split()], cwd=dst, env=env, check=True
                )
            for key in outputs:
                a = json.loads((dst / (key + ".json")).read_text())
                b = json.loads((src / (key + ".json")).read_text())
                same(a, b)
            print(name, "verified", ", ".join(outputs), flush=True)


if __name__ == "__main__":
    check()
    run()
