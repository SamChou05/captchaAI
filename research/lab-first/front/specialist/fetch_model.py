"""Fetch the authors' pinned code and weights into the scratch directory."""

import hashlib
import subprocess
import zipfile
from pathlib import Path

COMMIT = "73b11c9dc83e84daeb563d0c766831f2c66b0a18"
ASSETS = {
    "src.zip": (
        "https://codeload.github.com/SpatialVision/Orient-Anything-V2/zip/" + COMMIT,
        "13b11ce667c75d63cd65c13571b83999b6995a40ce798d4248797ca35632f9cf",
    ),
    "weights.pt": (
        "https://huggingface.co/Viglong/OriAnyV2_ckpt/resolve/34fe2ecbdb987a0fb98437af00600f22a0fdfb99/demo_ckpts/rotmod_realrotaug_best.pt",
        "7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb",
    ),
}


def main():
    work = Path(".work")
    work.mkdir(exist_ok=True)
    for name, (url, sha) in ASSETS.items():
        path = work / name
        if not path.exists():
            tmp = path.with_suffix(".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "1", url, "-o", tmp], check=True)
            tmp.replace(path)
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    with zipfile.ZipFile(work / "src.zip") as z:
        z.extractall(work)


if __name__ == "__main__":
    main()
