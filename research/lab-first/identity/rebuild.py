"""Recompute image-to-reference scores from the pinned Rapidata crop release."""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from features import dino, pixel, sface

WEIGHTS = {
    "dino3.safetensors": (
        "timm/vit_small_patch16_dinov3.lvd1689m/resolve/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors",
        "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
    ),
    "yunet.onnx": (
        "opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface_2.onnx": (
        "opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    "arcface.onnx": (
        "immich-app/buffalo_l/resolve/d09715916a0778919a770c343533641e250b8699/recognition/model.onnx",
        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    ),
}
VOTE = "detailed_results_identity_drift_at_step_5"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def fileid(source, model):
    return digest((source + ":" + model).encode())[:16]


def prepare_weights():
    import requests

    for name, (url, sha) in WEIGHTS.items():
        target = Path(name)
        if not target.exists():
            response = requests.get("https://huggingface.co/" + url, timeout=120)
            response.raise_for_status()
            assert digest(response.content) == sha, name
            target.write_bytes(response.content)
        assert digest(target.read_bytes()) == sha, name


def restore(data, shards, digests):
    import pyarrow.parquet as pq

    ids = data["ids"]
    photos = Path("photos")
    photos.mkdir(exist_ok=True)
    columns = [
        "photo_id",
        "model1",
        "model2",
        "reference_face",
        "image1",
        "image2",
        VOTE,
    ]
    found = []
    for shard in sorted(set(ids // 500)):
        table = pq.ParquetFile(shards / f"train-{shard:05}.parquet")
        start = 500 * shard
        for n in range(table.num_row_groups):
            stop = start + table.metadata.row_group(n).num_rows
            candidates = np.flatnonzero((ids >= start) & (ids < stop))
            if candidates.size:
                rows = table.read_row_group(n, columns=columns)
                for i in candidates:
                    r = rows.slice(int(ids[i] - start), 1).to_pylist()[0]
                    source = data["photos"][i]
                    assert source == r["photo_id"]
                    assert list(data["models"][i]) == [r["model1"], r["model2"]]
                    ballots = [b["votedFor"] for b in json.loads(r[VOTE])]
                    assert list(data["counts"][i]) == [
                        ballots.count("A"),
                        ballots.count("B"),
                    ]
                    for model, field in [
                        ("reference", "reference_face"),
                        (r["model1"], "image1"),
                        (r["model2"], "image2"),
                    ]:
                        key = fileid(source, model)
                        destination = photos / (key + ".jpg")
                        if not destination.exists():
                            im = Image.open(io.BytesIO(r[field]["bytes"])).convert(
                                "RGB"
                            )
                            buffer = io.BytesIO()
                            im.save(buffer, format="JPEG")
                            assert digest(buffer.getvalue()) == digests[key], key
                            destination.write_bytes(buffer.getvalue())
                    found.append(i)
            start = stop
    assert sorted(found) == list(range(len(ids)))


def render(data, source_folder=ROOT, prefix="reader"):
    with (source_folder / "readers.csv").open() as f:
        rows = list(csv.DictReader(f))
    idx = {row: i for i, row in enumerate(data["ids"])}
    for index, batch in enumerate(sorted({int(r["packet"]) for r in rows}), 1):
        folder = Path(f"{prefix}{index}")
        folder.mkdir(exist_ok=True)
        subset = [r for r in rows if int(r["packet"]) == batch]
        for start in range(0, len(subset), 3):
            trials = subset[start : start + 3]
            sheet = Image.new("RGB", (840, 296 * len(trials)), "#f6f6f6")
            d = ImageDraw.Draw(sheet)
            for line, r in enumerate(trials):
                ix = idx[int(r["row"])]
                source = data["photos"][ix]
                a, b = data["models"][ix]
                if int(r["flipped"]):
                    a, b = b, a
                for col, model in enumerate(("reference", a, b)):
                    f = Path("photos", fileid(source, model) + ".jpg")
                    im = (
                        Image.open(f)
                        .convert("RGB")
                        .resize((268, 268), Image.Resampling.LANCZOS)
                    )
                    x, y = col * 280 + 6, line * 296
                    sheet.paste(im, (x, y + 25))
                    d.text(
                        (x, y + 4),
                        (f"{r['item']}  ·  Original", "A", "B")[col],
                        fill="black",
                        font_size=15,
                    )
            sheet.save(folder / f"sheet_{start // 3 + 1:02}.png")
        (folder / "instructions.txt").write_text(
            (source_folder / "instructions.txt").read_text()
        )


def verify_features(refs, frozen, names):
    keys = sorted(set(refs) | set(refs.values()))
    outputs = [
        pixel(keys, refs),
        sface(keys, refs),
        sface(keys, refs, arc=True),
        dino(keys, refs),
    ]
    for k in refs:
        values = {name: x for d in outputs for name, x in d[k].items()}
        features = np.array([values[n] for n in names])
        np.testing.assert_allclose(features, frozen[k], rtol=1e-5, atol=1e-6)


def verify(data):
    frozen = dict(zip(data["feature_codes"], data["x"]))
    for batch in range(3):
        included = data["batch"] == batch
        refs = {}
        for photo, pair in zip(data["photos"][included], data["models"][included]):
            for model in pair:
                refs[fileid(photo, model)] = fileid(photo, "reference")
        verify_features(refs, frozen, data["names"])
        print("verified", batch, len(refs), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cache",
        type=Path,
        help="external directory for media, weights and packet sheets",
    )
    p.add_argument(
        "--shards",
        type=Path,
        help="data/ directory of the pinned source for restoring and validating source rows",
    )
    args = p.parse_args()
    shards = args.shards.resolve() if args.shards else None
    data = dict(np.load(ROOT / "inputs.npz"))
    args.cache.mkdir(exist_ok=True, parents=True)
    os.chdir(args.cache)
    digests = dict(zip(data["jpeg_codes"], data["jpeg_sha"]))
    if shards:
        restore(data, shards, digests)
    for key, sha in digests.items():
        assert digest((Path("photos") / (key + ".jpg")).read_bytes()) == sha, key
    render(data)
    prepare_weights()
    verify(data)


if __name__ == "__main__":
    main()
