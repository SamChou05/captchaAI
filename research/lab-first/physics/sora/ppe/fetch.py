"""Get precisely the public encoder, head and source modules used for inference."""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

from get_weights import SHA

VJ_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
NV_COMMIT = "a4915ca4faa1f15d3e6fb1825c37f18b1e187a73"
MLX_COMMIT = "5c7e5bca8e49c41feaecbd8b8cc2c11e72becde3"
CODE = (
    "https://raw.githubusercontent.com/nvidia-cosmos/cosmos-evaluator/"
    + NV_COMMIT
    + "/"
)
ASSETS = {
    "model.pt": (
        "https://huggingface.co/nvidia/physical-plausibility-evaluator/resolve/4712d5ba3167bbd744bf5b1a427b5c7b7b18d627/finevideo-attention-linear-v1/model.pt",
        "3e9c138560df5958f01c5f8629a3221f0d53e2c0459d013d353bc9fbe2c889e9",
    ),
    "vj.zip": (
        "https://codeload.github.com/facebookresearch/vjepa2/zip/" + VJ_COMMIT,
        "7e07b634ce33d743efbc81f2caae5a140170c90299de6266e14f8a0123e8ba76",
    ),
    "mlx-pinned.zip": (
        "https://codeload.github.com/dgrauet/vjepa2-mlx/zip/" + MLX_COMMIT,
        "a08fa7d63781e533b5b2602100fbdb722c2e4db150c698a578f49c4a5151ef2f",
    ),
}
MODULES = [
    "checks/physical_plausibility/" + s + ".py"
    for s in ["model", "features", "attention"]
]
MODULES += ["checks/utils/video.py", "checks/utils/video_codec.py", "utils/gpu.py"]


def check(path, sha):
    with Path(path).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha, path


def fetch(url, path):
    path = Path(path)
    if not path.exists():
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(r.content)


def main():
    for name, (url, sha) in ASSETS.items():
        fetch(url, name)
        check(name, sha)
        if name.endswith(".zip"):
            with zipfile.ZipFile(name) as archive:
                archive.extractall(".")
    for name in MODULES:
        fetch(CODE + name, "nvsrc/" + name)
    if not Path("backbone.pt").exists():
        subprocess.run([sys.executable, "get_weights.py"], check=True)
    check("backbone.pt", SHA)


if __name__ == "__main__":
    main()
