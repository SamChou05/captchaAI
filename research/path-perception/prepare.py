"""Prepare MIT maze geometry and human gaze summaries outside the repository."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

COMMIT = "f1073987df4174a44628f8063b19d74c28084f36"
URL = f"https://codeload.github.com/jazlab/Maze_Task_2022/zip/{COMMIT}"
SHA256 = "590bb4ebb5c766947189d221acee5f5fe09943498e0928ee5bb6caa5deec9fee"
MAZE = re.compile(r"maze_stimuli_full_200trial_2repeat/(\d+)$")
PERSON = re.compile(r"human_eye_data/S(\d+)/(\d+)\.json$")
SIDES = "LRTB"


def metadata(directory):
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "jaz.zip"
    if not file.exists():
        with urlopen(URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Unexpected source archive")
        file.write_bytes(content)
    else:
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("Unexpected source archive")
    return ZipFile(file)


def nearest_side(xy):
    x, y = xy
    return SIDES[np.abs([x, 19 - x, y, 19 - y]).argmin()]


def route(stimulus):
    points = np.array(stimulus[2])
    points[:, 1] = 19 - points[:, 1]
    return points


def properties(maze):
    p = route(maze)
    dx = np.diff(p, axis=0)
    change = np.where(np.any(dx[1:] != dx[:-1], axis=1))[0] + 1
    runs = np.diff(np.r_[0, change, len(dx)])
    lengths = np.abs(p[0] - p[-1])
    # An exit near a corner can be assigned to the wrong edge after a
    # minor gaze error. Measure this separately from path complexity.
    x, y = p[-1]
    corner = min(y, 19 - y) if x in (0, 19) else min(x, 19 - x)
    assert corner > 0
    return [
        len(dx),
        len(change),
        corner,
        1 / corner,
        runs.min(),
        runs.max(),
        lengths.sum(),
        nearest_side(p[0]) == nearest_side(p[-1]),
    ]


def extract(archive, directory):
    mazes = {}
    for file in archive.namelist():
        if tag := MAZE.search(file):
            mazes[int(tag[1])] = json.loads(archive.read(file))
    assert len(mazes) == 400
    # Each geometry appears twice with distinct metadata trial numbers.
    lookup = {}
    ids = []
    index = {}
    for i in sorted(mazes):
        key = json.dumps(mazes[i][:4])
        if key not in lookup:
            lookup[key] = len(ids)
            ids.append(i)
        index[i] = lookup[key]
    assert len(ids) == 200
    geometry = np.array([properties(mazes[i]) for i in ids], dtype=float)
    edges = np.array([nearest_side(route(mazes[i])[-1]) for i in ids])
    accuracy, duration, error, prior_accuracy = np.full((4, 200, 14, 2), np.nan)
    mismatches = short = found = 0
    for file in archive.namelist():
        tag = PERSON.search(file)
        if not tag:
            continue
        found += 1
        person, trial = int(tag[1]) - 1, int(tag[2])
        record = json.loads(archive.read(file))
        assert trial == record["maze_id"]
        points = route(mazes[trial])
        reported = np.column_stack([record["path_x"], record["path_y"]])
        # Convert normalized coordinates into grid units, y increasing down.
        reported = (reported - [0.1675, 0.1175]) / 0.035
        reported[:, 1] = 19 - reported[:, 1]
        if points.shape != reported.shape or not np.allclose(points, reported):
            mismatches += 1
            continue
        x, y = record["eye_x"], record["eye_y"]
        assert len(x) == len(y)
        if len(x) < 100:
            short += 1
            continue
        i = index[trial]
        slot = (i, person, int(trial != ids[i]))
        assert np.isnan(duration[slot])
        last = [(x[-1] - 0.1675) / 0.035, 19 - (y[-1] - 0.1175) / 0.035]
        assert np.isfinite(last).all()
        duration[slot] = len(x) / 1000
        accuracy[slot] = nearest_side(last) == edges[i]
        error[slot] = np.linalg.norm(np.array(last) - points[-1])
        previous = [(x[-100] - 0.1675) / 0.035, 19 - (y[-100] - 0.1175) / 0.035]
        prior_accuracy[slot] = nearest_side(previous) == edges[i]
    assert (found, mismatches, short) == (4652, 3, 2)
    np.savez_compressed(
        directory / "study.npz",
        ids=ids,
        geometry=geometry,
        edges=edges,
        duration=duration,
        accuracy=accuracy,
        error=error,
        prior_accuracy=prior_accuracy,
    )
    print("Prepared 4,647 recordings from 14 participants on 200 maze geometries.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    directory = cli.parse_args().directory
    with metadata(directory) as archive:
        extract(archive, directory)


if __name__ == "__main__":
    main()
