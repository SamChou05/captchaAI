"""Fetch the study's public assets outside the repository and verify each digest."""

import hashlib
import subprocess
import sys
from pathlib import Path

REV = "ae54475df6f41a491d7615100feb19263dec13f7"
OSF = {
    "life.xlsx": "bcm93",
    "A1.png": "gs93x",
    "B1.png": "hg6nu",
    "C1.png": "j7nf5",
    "D1.png": "kwj85",
    "E1.png": "wp4gu",
    "F1.png": "n5fsb",
    "A5.png": "zem75",
    "B5.png": "sd8bx",
    "C5.png": "s8tup",
    "D5.png": "eyzdh",
    "E5.png": "qc7dt",
    "F5.png": "3rgjd",
}
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
URLS = {
    **{k: f"https://osf.io/download/{v}/" for k, v in OSF.items()},
    "paldata.zip": DRIVE + "1f--5ju-vuhxtzXlAvH3VJ7tyHk9rw4Bb",
    "pal.pt": DRIVE + "1I5FX4wBPxELjxeJ_H34ugK-ALZq_SPj1",
    "trufor.tar.gz": f"https://codeload.github.com/grip-unina/TruFor/tar.gz/{REV}",
    "trufor.zip": "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    digests = Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    for line in digests:
        h, name = line.split()
        path = folder / name
        if path.exists() and digest(path) == h:
            continue
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "2", "-o", str(tmp), URLS[name]], check=True
        )
        if digest(tmp) != h:
            raise ValueError(f"Digest mismatch for {name}")
        tmp.replace(path)
    subprocess.run(
        [
            "tar",
            "xzf",
            "trufor.tar.gz",
            "--strip-components=1",
            f"TruFor-{REV}/TruFor_train_test/lib",
        ],
        cwd=folder,
        check=True,
    )
    subprocess.run(
        ["unzip", "-oq", "trufor.zip", "weights/trufor.pth.tar"], cwd=folder, check=True
    )
    subprocess.run(["unzip", "-oq", "paldata.zip", "test/*"], cwd=folder, check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
