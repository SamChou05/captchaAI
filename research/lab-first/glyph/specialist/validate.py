"""Check row alignment, exact crop pixels, vector readout and the original CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import checksum
from prepare import CODE, ROOT, crop_for_row


def read(name):
    return list(map(json.loads, (ROOT / name).read_text().splitlines()))


def upstream():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "4"
    scripts = [
        [
            "textverifier.verify_release",
            "--root",
            ".",
            "--benchmark",
            ".",
            "--check-checkpoint",
        ],
        [
            "textverifier.evaluate",
            "--benchmark",
            ".",
            "--checkpoint",
            "assets/textverifier_stage3.pth",
            "--prototypes",
            "assets/textverifier_k10_q90.pt",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--batch-size",
            "64",
            "--output",
            "official/fp32.jsonl",
        ],
    ]
    for args in scripts:
        subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT, env=env)


def main():
    if "--official" in sys.argv:
        upstream()
    rows = read("manifest.jsonl")
    scores = read("scores.jsonl")
    expected = pq.read_table(ROOT / "annotations.parquet").to_pylist()
    current = None
    for i, (r, s) in enumerate(zip(rows, expected, strict=True)):
        assert all(r[k] == v for k, v in s.items()) and i == r["row"]
        if r["image_id"] != current:
            with Image.open(ROOT / r["image_path"]) as im:
                original = im.copy()
            current = r["image_id"]
        with Image.open(ROOT / r["crop_path"]) as crop:
            assert np.array_equal(
                np.asarray(crop), np.asarray(crop_for_row(original, r["rect"]))
            )
    media = pq.ParquetFile(ROOT / "images.parquet")
    for batch in media.iter_batches(batch_size=8):
        for item in batch.to_pylist():
            assert (ROOT / item["image_path"]).read_bytes() == item["image"]["bytes"]
    pack = torch.load(
        ROOT / "assets/textverifier_k10_q90.pt", map_location="cpu", weights_only=True
    )
    bank = pack["prototypes"].numpy()
    chars = np.array([r["char"] for r in rows])
    idx = np.array([pack["char_to_index"].get(c, -1) for c in chars])
    ids = [r["sample_id"] for r in rows]
    assert ids == [s["sample_id"] for s in scores]
    covered = idx >= 0
    errors = np.array([s["error_score"] for s in scores], dtype=float)
    pred = np.array([s["pred_render_error"] for s in scores])
    assert np.array_equal(pred, errors > pack["thr"])
    assert np.array_equal(covered, [s["covered"] for s in scores])
    with np.load(ROOT / "embeddings.npz") as out:
        assert np.array_equal(ids, out["sample_id"])
        assert np.array_equal(covered, out["covered"])
        assert np.all(out["target_available"])
        sim = out["prototype_similarities"]
        img = out["image_embedding"]
        target = out["target_embedding"]
        assert img.shape == target.shape == (7127, 1024) and sim.shape == (7127, 10)
        for arr in (img, target, out["nearest_prototype_embedding"][covered]):
            assert np.allclose(np.linalg.norm(arr, axis=-1), 1)
        assert np.array_equal(1.0 - sim[covered].max(1), errors[covered])
        assert np.isnan(sim[~covered]).all() and np.isnan(errors[~covered]).all()
        nearest = out["nearest_prototype_index"]
        assert (
            np.array_equal(nearest[covered], sim[covered].argmax(1))
            and (nearest[~covered] == -1).all()
        )
        assert np.allclose(
            out["nearest_prototype_embedding"][covered],
            bank[idx[covered], nearest[covered]],
            atol=1e-6,
        )
        direct = np.einsum("nd,nkd->nk", img[covered], bank[idx[covered]])
        assert np.allclose(direct, sim[covered], atol=2e-6)
    _, unique = np.unique(chars, return_index=True)
    valid = unique[covered[unique]]
    means = bank.mean(axis=1)
    means /= np.linalg.norm(means, axis=-1, keepdims=True)
    cosine = target[valid] @ means.T
    rank = (cosine > cosine[np.arange(len(valid)), idx[valid], None]).sum(1) + 1
    result = {
        "images": media.metadata.num_rows,
        "annotated_images": len({r["image_id"] for r in rows}),
        "crops": len(rows),
        "errors": sum(r["render_error"] for r in rows),
        "characters": len(unique),
        "covered": int(sum(covered)),
        "covered_chars": len(valid),
        "target_nearest_own_centroid": int(sum(rank == 1)),
        "max_target_rank": int(rank.max()),
        "hashes": {
            p: checksum(ROOT / p)
            for p in ("manifest.jsonl", "scores.jsonl", "embeddings.npz")
        },
    }
    if (ROOT / "official/fp32.jsonl").exists():
        cpu = read("official/fp32.jsonl")
        assert ids == [s["sample_id"] for s in cpu]
        assert np.array_equal(covered, [s["scored"] for s in cpu])
        delta = np.abs(
            errors[covered]
            - np.array([s["error_score"] for s in cpu], dtype=float)[covered]
        )
        result["official_cpu"] = {
            "flips": int(sum(pred != [s["pred_render_error"] for s in cpu])),
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
        }
    print(result)
    (ROOT / "validation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
