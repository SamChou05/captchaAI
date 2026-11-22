"""Fetch DINOv3 alone, or additionally both automatic labelers."""

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from fetch import download


def main():
    w = ROOT / ".work"
    full = "--all" in sys.argv
    for row in json.loads((ROOT.parent / "sources.json").read_text()):
        if row["file"] == "dino3.safetensors" or (full and row["group"] == "doctor"):
            download(row, w)
    if full:
        cfg = json.loads((ROOT / "model.json").read_text())
        base = (
            "https://huggingface.co/"
            + cfg["repo"]
            + "/resolve/"
            + cfg["revision"]
            + "/"
        )
        for name, sha in cfg["hashes"].items():
            download({"file": "qwen/" + name, "url": base + name, "sha256": sha}, w)


if __name__ == "__main__":
    main()
