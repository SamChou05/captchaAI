"""Fetch the pinned public source, dataset and model into the external cache."""

import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(
    os.getenv("GLYPH_CACHE", "/private/tmp/lab-first/glyph/specialist")
).resolve()
CODE = ROOT / "TextVerifier-b5df1bfe798a525b2b6ec1f948013abf99152b5c"
MODEL = "https://huggingface.co/ATH-MaaS/TextVerifier-CJK-CLIP/resolve/adc233a117cbb039842b245b5acf84e0143a5f11/"
DATA = "https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH/resolve/13c361bae82aaf824d0b035aaf3e316b06d3e972/data/"
FILES = {
    "source.zip": (
        "https://codeload.github.com/ATH-MaaS/TextVerifier/zip/b5df1bfe798a525b2b6ec1f948013abf99152b5c",
        "e35a0e76d22672a4d8bdd8e37f564e63d00bdae47b51dac0ba290c034d299b70",
    ),
    "annotations.parquet": (
        DATA + "annotations/test-00000-of-00001.parquet",
        "07966d8d7412a66af0e2290634ea186c8363d8d33d9fd0f1b933db5d174e04ed",
    ),
    "images.parquet": (
        DATA + "images/test-00000-of-00001.parquet",
        "7ce2b58ed4885782d50b79a21802eb03ac5d3da2406326ca25c4e0ff7622d8f8",
    ),
    "assets/textverifier_stage3.pth": (
        MODEL + "textverifier_stage3.pth",
        "ee6860f93debc240bfdef5572cd2ce9359c84e0c8e2552a4047919ba59780ef3",
    ),
    "assets/textverifier_k10_q90.pt": (
        MODEL + "textverifier_k10_q90.pt",
        "4715d16f43dff5e8e21c76d5b564cced592722b5734b6946dc3af1da665f53f3",
    ),
    "assets/prototype_metadata.json": (
        MODEL + "prototype_metadata.json",
        "b4c2812a7d5325b58fe36322007a604609f1dee2770f1628359f16b434093bcf",
    ),
    "assets/manifest.sha256": (
        MODEL + "manifest.sha256",
        "5825995cc60d5bcfe4d298f2b8eae0d296396c534637e9898ba6035b17b6b3d9",
    ),
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for name, (url, digest) in FILES.items():
        dest = ROOT / name
        if dest.exists() and checksum(dest) == digest:
            continue
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(".download")
        with urlopen(url, timeout=120) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, 2**20)
        if checksum(tmp) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        tmp.replace(dest)
    with ZipFile(ROOT / "source.zip") as z:
        for member in z.namelist():
            if (
                member.startswith(CODE.name + "/textverifier/")
                or member == CODE.name + "/LICENSE"
            ):
                z.extract(member, ROOT)


if __name__ == "__main__":
    main()
