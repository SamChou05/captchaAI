"""Retrieve the three trial tables needed for the numerical replay.

For optional feature regeneration pass --images, then extract rmit.rar and
supply UNISAL_ROOT and DINO_ROOT as described in README.
"""

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

scene = "https://raw.githubusercontent.com/alanzhihaolu/changeBlindness/fc8fa379e95a535d65e43bd748cc7dd088c52c10/FChange/SCEGRAM_Change/"
rmit = "https://api.figshare.com/v2/file/download/"
files = {
    "pilot1.csv": (
        scene + "data/fcb02-pilot_2021_10_14.csv",
        "9dde048cc48e032e9adeab672b9aef5ca7acf6a11c74f1e80f6492566e8920cb",
    ),
    "pilot2.csv": (
        scene + "data/fcb02-pilot2_2021_10_26.csv",
        "c4cfa126eac6e59d9f4e4cc932b19e2a70c9e0268e5e736d43bf2de16b2a73b3",
    ),
    "rmit_trials.csv": (
        rmit + "64359441",
        "9d89f6b6911ef2e70929ba5392e9caf1cb0f7f100ee33c4f4a539ac755158213",
    ),
}
if "--images" in sys.argv:
    files.update(
        {
            "roi.csv": (
                scene + "main/Input/ROIs_w_delay.csv",
                "566fde84d23f7fa34f038739fd5eb0b9b04450e9cb4bec0b6d11f60102d16642",
            ),
            "rmit_params.csv": (
                rmit + "64359435",
                "782c5c0644fb0f9f053b5fc3333b99c668cf44313d0fd5eebc96f7d72934bb19",
            ),
            "rmit.rar": (
                rmit + "64359045",
                "730a206843282c0bf813b176064a8e39aca24e54445631d1fcc426ba5e416309",
            ),
        }
    )


def fetch(file, url, digest=None):
    path = Path(file)
    partial = path.with_suffix(path.suffix + ".part")
    candidate = path
    if not path.exists():
        candidate = partial
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "240",
                url,
                "-o",
                str(partial),
            ],
            check=True,
        )
    if digest:
        with open(candidate, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Invalid SHA-256 for {candidate}")
    if candidate != path:
        partial.replace(path)


for file, (url, digest) in files.items():
    fetch(file, url, digest)
if "--images" in sys.argv:
    Path("scegram").mkdir(exist_ok=True)
    with open("roi.csv") as src:
        for row in csv.DictReader(src):
            for key in ["first_image", "second_image"]:
                name = row[key]
                assert Path(name).name == name
                fetch("scegram/" + name, scene + "main/Images/" + name)
