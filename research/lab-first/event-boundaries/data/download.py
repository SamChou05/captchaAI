"""Acquire versioned source data from the research releases. Run in a scratch directory."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

META = {
    "raw.pkl": (
        "https://drive.google.com/uc?export=download&id=1ZuFWRaqylR7LxWaXtk7G8yRUIpkYw_gw",
        "2ecd5a1f8366b6d86dec56a39d95db96b2adc9fb9badc6d9a26615d5bef92a3b",
    ),
    "ddm.pkl": (
        "https://drive.google.com/uc?export=download&id=1opjGA4eC5-IBHehMOSkXcY1MFEUAJNPG",
        "3e1242db3a7d96f9523e5ed93f6abce8eaea1e7c28d4ddb37c237ff284b7cdf7",
    ),
    "source.zip": (
        "https://codeload.github.com/JaejunHwang/DiffGEBD/zip/963ae17b74c45dc462e3ea53f39a331989fc247b",
        "9900f5051c4c6bc0b638e657049ba54a53378134007dd3a1c2e156e63024ad3f",
    ),
    "blobs.json": (
        "https://huggingface.co/api/datasets/Mhara/kinetics400/revision/e82e8c9f3eb8781eaf2dfe4cbfbe5b742a6d04e0?blobs=true",
        None,
    ),
}
MODEL = {
    "config.yaml": (
        "https://drive.google.com/uc?export=download&id=1yYdyIuREd4QZZgBXnklppg0NkTmkRdB7",
        "e67b5cad8c2a6d6295fcbcc1eef5f2060cb8ddb20ec852b3522b505d98026c7e",
    ),
    "model.pth": (
        "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1ISal0qcdP-pYKzAorxgmPTdx9OLoViNW",
        "46fce919f01016759c1cd15d1dce7e4de7e571a2738ed9de4be9509487742e19",
    ),
}
CSN_SHA = "ae5ced888867da94ac1e93febabf13dbe04704d248b525bbf92818d97ae8f309"
ARCHIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1S4M-xnKpjWFGBimcRYzlEDFhDsWQWF_-"
SIZE = 9460385163
MEMBER = "output/x4_csn_basic/model_pred_dict_epoch08.pkl"
MIRROR = "https://huggingface.co/datasets/Mhara/kinetics400/resolve/e82e8c9f3eb8781eaf2dfe4cbfbe5b742a6d04e0"
REV = "963ae17b74c45dc462e3ea53f39a331989fc247b"


def check(path, sha):
    if sha:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected SHA-256 for {path}")


def fetch(item):
    dest, (url, sha) = item
    path = Path(dest)
    if path.exists():
        check(path, sha)
        return
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    check(tmp, sha)
    tmp.replace(path)


def fill(file, start, end):
    req = urllib.request.Request(ARCHIVE, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise ValueError("Unexpected range in the EfficientGEBD archive")
        file.seek(start)
        shutil.copyfileobj(resp, file)


def csn():
    # Fetch the central directory and selected ZIP member, ~10 MB of 9.46 GB.
    dest = Path("csn.pkl")
    if dest.exists():
        check(dest, CSN_SHA)
        return
    tmp = Path("csn.part")
    with tempfile.TemporaryFile() as f:
        fill(f, SIZE - 1024 * 1024, SIZE - 1)
        with zipfile.ZipFile(f) as z:
            info = z.getinfo(MEMBER)
            fill(
                f,
                info.header_offset,
                info.header_offset + info.compress_size + len(MEMBER) + 1000,
            )
            tmp.write_bytes(z.read(MEMBER))
    check(tmp, CSN_SHA)
    tmp.replace(dest)


def setup_diff():
    # Match the checkpoint's single-map DiffHead and permit non-CUDA devices.
    changes = {
        "modeling/basicGEBD.py": (
            "self.diff_head = DiffHead_former(",
            "self.diff_head = DiffHead(",
        ),
        "modeling/time_transformer.py": (
            "embeddings).cuda()",
            "embeddings).to(time.device)",
        ),
        "modeling/diffusion_model.py": (
            "pretrained=True, norm_layer=",
            "weights=None, norm_layer=",
        ),
    }
    with zipfile.ZipFile("source.zip") as z:
        for name in z.namelist():
            rel = name.removeprefix(f"DiffGEBD-{REV}/")
            if not (
                rel.startswith(("modeling/", "utils/"))
                and rel.endswith(".py")
                or rel.startswith("data/k400_mr345_val_")
                or rel == "LICENSE"
            ):
                continue
            path = Path("DiffGEBD-main", rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            body = z.read(name)
            if rel in changes:
                before, after = changes[rel]
                assert before.encode() in body
                body = body.replace(before.encode(), after.encode())
            path.write_bytes(body)


def main(media):
    if media:
        Path("videos").mkdir(exist_ok=True)
        files = {
            f["rfilename"]: f
            for f in json.loads(Path("blobs.json").read_text())["siblings"]
        }
        source = dict(MODEL)
        for uid, name in json.loads(Path("available.json").read_text()).items():
            source[f"videos/{uid}.mp4"] = (
                MIRROR + "/" + name,
                files[name]["lfs"]["sha256"],
            )
    else:
        source = META
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, source.items()))
    if not media:
        csn()
        setup_diff()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", action="store_true")
    main(parser.parse_args().media)
