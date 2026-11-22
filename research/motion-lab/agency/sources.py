"""Read published agency data in memory. Return only fields needed for analysis."""

import csv
import hashlib
import io
from collections import defaultdict
from typing import NamedTuple
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

BASE = "https://raw.githubusercontent.com/ShiyunCMC/FMD_public/837be2ffdea844641e48c1e3579a39d5e36751a9"
SOURCES = {
    "e1.csv": (
        f"{BASE}/Exp1_data.csv",
        "e149c7c1fd2821e3d83c39f6130d127da65bf7ba2d024739879e122d8d1e4182",
    ),
    "e2.csv": (
        f"{BASE}/Exp2_data.csv",
        "ebc54edac72ce85218f666a245a831b98b14fb3af0d9eb92bfffd98b64951100",
    ),
    "bids.zip": (
        "https://osf.io/download/ber3q/",
        "9028c6bbba00c712238b04af15ec4a8e47fad9267f4666f20c70084b09a026c4",
    ),
    "trajectory.zip": (
        "https://osf.io/download/t5nxv/",
        "2a9bd252eedf32c8d8522ab53024c5f70cf9b6f023a2380c5d7a0af15ce8e7db",
    ),
}
SEED = 29937
WINDOW = 144


class DotChoice(NamedTuple):
    index: int
    correct: bool
    catch: bool
    timeout: bool


class Gestures(NamedTuple):
    person: np.ndarray
    trial: np.ndarray
    gain: np.ndarray
    time: np.ndarray
    correct: np.ndarray
    actual: np.ndarray
    shuffled: np.ndarray


def archive(directory, name):
    url, digest = SOURCES[name]
    if directory is None:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    else:
        raw = (directory / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {name}")
    return io.BytesIO(raw)


def adults(directory, number):
    ids = defaultdict(list)
    level = "control_level" if number == 1 else "controlLevel"
    keys = {"65", "66"} if number == 1 else {"81", "82"}
    with io.TextIOWrapper(archive(directory, f"e{number}.csv")) as file:
        for row in csv.DictReader(file):
            part = row["test_part"]
            if part == "score trial":
                continue
            timeout = part == "fail_trial"
            catch = "catch" in part
            assert catch == (float(row[level]) == 0.25)
            assert timeout == (float(row[level]) == -1)
            assert row["correct"] in ("1", "NA")
            assert timeout or row["key_press"] in keys
            trial = DotChoice(
                int(row["trial_index"]), row["correct"] == "1", catch, timeout
            )
            ids[row["ID"]].append(trial)
    assert len(ids) == (99 if number == 1 else 94)
    return [sorted(rows, key=lambda t: t.index) for rows in ids.values()]


def replication(directory):
    people = []
    with ZipFile(archive(directory, "bids.zip")) as z:
        for name in z.namelist():
            if name.startswith("data_bids_anon/") and name.endswith(
                "task-dotMotion_beh.tsv"
            ):
                with io.TextIOWrapper(z.open(name)) as file:
                    trials = csv.DictReader(file, delimiter="\t")
                    people.append(
                        [
                            DotChoice(
                                i,
                                row["correct"] == "True",
                                row["trial"] == "catch",
                                False,
                            )
                            for i, row in enumerate(trials)
                        ]
                    )
    assert len(people) == 195
    return people


def motion_features(delta):
    speed = np.linalg.norm(delta, axis=1)
    length = speed.sum() + 1e-5
    active = speed > 0
    direction = delta[active] / speed[active, None]
    turn = reversal = 0
    if len(direction) > 1:
        cosine = (direction[:-1] * direction[1:]).sum(axis=1)
        turn = np.mean(1 - cosine)
        reversal = np.mean(cosine < 0)
    trace = np.vstack([np.zeros(2), delta.cumsum(axis=0)])
    return [
        active.mean(),
        np.log1p(speed.mean()),
        np.log1p(speed.std()),
        np.linalg.norm(delta.sum(axis=0)) / length,
        np.abs(delta[:, 0]).sum() / length,
        turn,
        reversal,
        np.linalg.norm(np.ptp(trace, axis=0)) / length,
    ]


def shuffle_directions(delta, rng):
    speed = np.linalg.norm(delta, axis=1)
    moving = speed > 0
    direction = delta[moving] / speed[moving, None]
    shuffled = delta.copy()
    shuffled[moving] = speed[moving, None] * rng.permutation(direction)
    return shuffled


def gestures(directory):
    rng = np.random.default_rng(SEED)
    meta, actual, surrogate = [], [], []
    with ZipFile(archive(directory, "trajectory.zip")) as z:
        names = sorted(n for n in z.namelist() if n.endswith("results.csv"))
        assert len(names) == 167
        for person, name in enumerate(names):
            record = z.read(name.replace("results.csv", "mouse.mat"))
            trace = loadmat(io.BytesIO(record))["mouseMovement"]
            with io.TextIOWrapper(z.open(name)) as file:
                for row in csv.DictReader(file):
                    gain = float(row["actual control"])
                    trial = int(row["trial no."])
                    ok = int(row["accuracy"])
                    assert ok == int(row["response"] == row["target ID"])
                    meta.append((person, trial, gain, float(row["rt"]), ok))
                    block = trace[trace[:, 0] == trial][:WINDOW]
                    if len(block) < WINDOW:
                        actual.append([np.nan] * 8)
                        surrogate.append([np.nan] * 8)
                        continue
                    assert np.all(np.diff(block[:, 1]) == 1)
                    delta = block[:, 2:4].astype(float)
                    actual.append(motion_features(delta))
                    surrogate.append(motion_features(shuffle_directions(delta, rng)))
    assert len(meta) == 7014
    cols = [np.array(v) for v in zip(*meta)]
    actual = np.array(actual)
    surrogate = np.array(surrogate)
    assert np.isfinite(actual[:, 0]).sum() == 6556
    assert np.allclose(actual[:, :3], surrogate[:, :3], equal_nan=True)
    return Gestures(*cols, actual, surrogate)
