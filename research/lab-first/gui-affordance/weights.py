"""Download the pinned DINOv2-small weights and config and verify their digests."""

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "cache/dino"
URL = "https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/"
DIGEST = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for f, expected in DIGEST.items():
        path = ROOT / f
        if path.exists():
            data = path.read_bytes()
        else:
            data = subprocess.check_output(["curl", "-fsSL", "--retry", "2", URL + f])
        assert hashlib.sha256(data).hexdigest() == expected
        if not path.exists():
            path.write_bytes(data)
    print("DINOv2 checkpoint verified.")


if __name__ == "__main__":
    main()
