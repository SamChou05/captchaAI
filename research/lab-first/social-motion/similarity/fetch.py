"""Download the publicly released study tables and pose features."""

import hashlib
import json
import zipfile
from pathlib import Path

import requests

BG = "fed53d7d9984deed922ca48f013eb59fa2ed8c35"
SJ = "af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2"
SROOT = "https://raw.githubusercontent.com/garciakathy/similarity-judgments-data-driven/af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2/data/utils/"
MP = "https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2/resolve/4328cf26390c98c5e3c738b4460a05b95f4911f5/"


def get(name, url, checksum=None):
    p = Path(name)
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        with requests.get(url, timeout=90, stream=True) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        tmp.replace(p)
    if checksum is not None:
        kind, sha = checksum.split(":")
        with p.open("rb") as f:
            assert hashlib.file_digest(f, kind).hexdigest() == sha
    return p


def main():
    source = "https://codeload.github.com/garciakathy/bgs-finetuning/zip/" + BG
    path = get(
        "bg.zip",
        source,
        "sha256:32765e145b4f18d1b72e7dccd82178427c4c9e3987539a0e6a1033ae901fdaf2",
    )
    with zipfile.ZipFile(path) as z:
        z.extractall(".")
    for name in ["test_triplets.csv", "train_categories.csv", "test_categories.csv"]:
        get("sj_" + name, SROOT + name)
    get(
        "sj.tree",
        "https://api.github.com/repos/garciakathy/similarity-judgments-data-driven/git/trees/"
        + SJ
        + "?recursive=1",
    )
    get(
        "individual_subject_ratings.csv",
        "https://osf.io/download/xjz6a/",
        "sha256:d53e11e17b405195e7644ec351fca00a54a64661dcd23eb2692f7b89e0842942",
    )
    release = json.loads(
        get("zen.json", "https://zenodo.org/api/records/23195014").read_text()
    )
    chunks = []
    for r in release["files"]:
        if r["key"].startswith("mesh_video_level_features.zip.part_"):
            chunks.append(
                get("zen-data/" + r["key"], r["links"]["self"], r["checksum"])
            )
    assert len(chunks) == 6
    with Path("pose-data.zip").open("wb") as f:
        f.writelines(c.read_bytes() for c in sorted(chunks))
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]:
        get("mpnet/" + name, MP + name)
    get(
        "mpnet/model.safetensors",
        MP + "model.safetensors",
        "sha256:b5722100700c48b74c9c199c5f39ff9493c94d1497f719e791d4bc3861d7714a",
    )


if __name__ == "__main__":
    main()
