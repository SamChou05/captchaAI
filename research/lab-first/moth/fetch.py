"""Retrieve natural bird stimuli, published behavioral records and frozen detector."""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

MEDIA = {
    "nightdata.zip": (
        "https://zenodo.org/records/4983941/files/Click%20Data.zip?download=1",
        "b6e7ccd62fa67e4b05203d550b9ecd51301d2bf5dda232deaeef18b82fbfaf69",
    ),
    "night.zip": (
        "https://codeload.github.com/nebogeo/where-is-that-nightjar/zip/dc811d4e1d5c30e72818624c3eae228cacf44bd6",
        "6f83e33dfbb3d4b91d82285ba3e281f287a0e777b3dd1ba2734449254e21ff3a",
    ),
}
MODEL = {
    "model.safetensors": "6c321deba6f15147f325566d0470e75e7258bf481f5e0b6c667659530d40019e",
    "birefnet.py": "2a45b4e0ece72d7c4212bca1a988e7d7e52bfe9f98ec59c58b8809c8a8b7a831",
    "BiRefNet_config.py": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52",
}
BASE = "https://huggingface.co/ZhengPeng7/BiRefNet-COD/resolve/6aa747035f7b70caa1c66cd5c128d6e9c654ddd0"


def get(path, url, sha):
    out = path if path.exists() else path.with_suffix(".part")
    if out != path:
        with urllib.request.urlopen(url, timeout=120) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    with out.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    if out != path:
        out.replace(path)


def main(weights):
    for name, (url, sha) in MEDIA.items():
        get(Path(name), url, sha)
    with zipfile.ZipFile("nightdata.zip") as z:
        z.extract("Adult Nightjar Data.csv")
    with zipfile.ZipFile("night.zip") as z:
        for member in z.namelist():
            if "/images/photos/Reflectance_" in member or member.endswith(
                "/scm/game.jscm"
            ):
                z.extract(member)
    if weights:
        Path("biref").mkdir(exist_ok=True)
        for name, sha in MODEL.items():
            get(Path("biref", name), BASE + "/" + name, sha)


if __name__ == "__main__":
    main("--weights" in sys.argv)
