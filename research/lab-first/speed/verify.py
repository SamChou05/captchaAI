"""Independently verify speed, rating and retiming claims and rerun analyses."""

import hashlib
import json
import subprocess
import sys

import numpy as np

from jump_inputs import NEW, OLD, table
from people import ROOT, build, records, split


def read(name):
    data = [
        json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()
    ]
    d = {x["id"]: x for x in data}
    assert len(d) == len(data)
    return d


def sources():
    assert records() == build()
    d = np.load(ROOT / "jump_ratings.npz")
    for name, file, sheet in [
        ("intact", NEW, "Original motion"),
        ("scrambled", NEW, "Scrambled motion"),
        ("height", OLD, "Individual"),
    ]:
        grid, x = table(file, sheet)
        np.testing.assert_array_equal(grid, d["grid"])
        np.testing.assert_array_equal(
            x.transpose(0, 2, 1) if name == "height" else x, d[name]
        )
    for name, _, sha, _ in json.loads((ROOT / "files.json").read_text()):
        file = ROOT / "cache" / name
        if file.exists():
            assert hashlib.sha256(file.read_bytes()).hexdigest() == sha


def main():
    _, _fold, rate, response, _ = split()
    assert (rate == response).sum() == 449 and rate.shape == (177, 3)
    assert np.all(np.sort(rate, axis=1) == np.arange(-1, 2))
    for e in range(3):
        votes = [np.mean(response[rate[:, e] == k, e] == 0) for k in [-1, 0, 1]]
        assert np.argmax(votes) == 1
    data = read("sora_official")
    fast = read("sora")
    ref = read("exact_sora")
    assert len(data) == len(fast) == 180 and len(ref) == 3
    assert all(data[i]["sha256"] == r["sha256"] for i, r in fast.items())
    for i, r in ref.items():
        np.testing.assert_allclose(data[i]["speed"], r["speed"], atol=1e-6)
    for row in data.values():
        assert row["frames"] == 150 and row["speed"] > 0 and np.isfinite(row["speed"])
        assert len(row["trace"]) == 3
        for r in row["trace"]:
            np.testing.assert_allclose(
                r["speed"], np.exp(np.mean(r["log_outputs"])) / r["sampling_factor"]
            )
    raw = np.load(ROOT / "jump_ratings.npz")
    grid = raw["grid"]
    for k, n in [("intact", 130), ("scrambled", 126), ("height", 32)]:
        assert raw[k].shape == (n, 9, 9)
    peaks = raw["intact"].mean(0)
    i, j = np.unravel_index(peaks.argmax(), peaks.shape)
    assert grid[i] == 1.19 and grid[j] == 1.0
    summary = json.loads((ROOT / "jumps.json").read_text())["intact_swaps"]["means"]
    np.testing.assert_allclose(
        peaks[np.tril_indices(9, -1)].mean(), summary["faster_ascent"]
    )
    np.testing.assert_allclose(peaks[~np.eye(9, dtype=bool)].mean(), summary["physics"])
    model = json.loads((ROOT / "jump_model.json").read_text())
    assert len(model) == 81 and sum("source_estimate" in r for r in model) == 6
    for i in range(9):
        for j in range(9):
            assert model[i * 9 + j]["frames"] == model[j * 9 + i]["frames"]
            assert (
                model[i * 9 + j]["ascent"] == grid[i]
                and model[i * 9 + j]["descent"] == grid[j]
            )
    if "--sources" in sys.argv:
        sources()
    if "--sora" in sys.argv:
        from pathlib import Path

        path = Path(sys.argv[sys.argv.index("--sora") + 1])
        manifest = {
            r["id"]: r["sha256"]
            for r in map(json.loads, (path / "manifest.jsonl").read_text().splitlines())
        }
        for i, r in data.items():
            assert (
                manifest[i]
                == r["sha256"]
                == hashlib.sha256(
                    (path / "videos" / (i + ".mp4")).read_bytes()
                ).hexdigest()
            )
    for name in ["people", "study", "direct", "transfer", "jumps"]:
        subprocess.run(
            [sys.executable, name + ".py", "--check"],
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
        print("reproduced", name, flush=True)


if __name__ == "__main__":
    main()
