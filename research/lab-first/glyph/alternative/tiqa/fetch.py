"""Extract the ratings CSV from a reproducible byte range of the authors' archive."""

import hashlib
import subprocess
import zlib
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/deepfakesMSU/TIQA_crops_and_images/resolve/3bc5d33a4356b4c202e424df541a2d04323fa0cd/tiqa_images.tar.gz"
# Known byte-aligned DEFLATE block before the CSV in this pinned gzip archive.
SPAN = "2526349867-2538849867"
HASH = "d3aed69b69f73e5efba313e9c443ef0888a2a2e72eab955950344d19ac8f8641"


def recover(part, fill):
    decoder = zlib.decompressobj(-15, zdict=bytes([fill]) * 32768)
    raw = decoder.decompress(part)
    pos = raw.index(b"tiqa_images/TIQA_Images.csv")
    length = int(raw[pos + 124 : pos + 136].strip(b"\x00 "), 8)
    return raw[pos + 512 : pos + 512 + length]


def main():
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--max-filesize",
            "13000000",
            "-r",
            SPAN,
            SOURCE + "?r=" + SPAN,
        ]
    )
    csv = recover(data, 0)
    # No byte in the extracted member can depend on the unknown initial dictionary.
    assert csv == recover(data, 255)
    assert hashlib.sha256(csv).hexdigest() == HASH
    Path("ratings.csv").write_bytes(csv)


if __name__ == "__main__":
    main()
