"""Get the three pinned public annotation/score CSVs, without video downloads."""

import hashlib
from pathlib import Path

import requests

OUT = Path("inputs")
CATALOG = {
    "train.data": (
        "videophy2_train",
        "5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c",
        "videophy2_training.csv",
        "076a03584da28a0622aa9f3bdad71f52c3d8afef2025d34f7ecd9e4ef081a42c",
    ),
    "test.data": (
        "videophy2_test",
        "90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b",
        "videophy2_test.csv",
        "85a6690b9508b7e69c592f3cbcbc4113efd3a573eb5ec69d6ae030a8ffb8a4e7",
    ),
    "scores.csv": (
        "videophy2_autoeval_scores",
        "5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c",
        "videophy2_autoeval_scores.csv",
        "ffaf935317fee5af0d5940a9b92be4f439337e8ac4596c00e573055f27b4015d",
    ),
}


def main():
    OUT.mkdir(exist_ok=True)
    for name, (repo, rev, src, sha) in CATALOG.items():
        p = OUT / name
        if p.exists():
            data = p.read_bytes()
        else:
            url = f"https://huggingface.co/datasets/videophysics/{repo}/resolve/{rev}/{src}"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            data = r.content
        assert hashlib.sha256(data).hexdigest() == sha
        if not p.exists():
            p.write_bytes(data)


if __name__ == "__main__":
    main()
