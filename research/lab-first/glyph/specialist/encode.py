"""Export the frozen model's scores and embeddings without fitting any labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textverifier.evaluate import metrics
from textverifier.inference import DEFAULT_DATA_DIR, IDSDictionary, TextVerifier

from prepare import ROOT


def load_verifier():
    return TextVerifier(
        ROOT / "assets/textverifier_stage3.pth",
        ROOT / "assets/textverifier_k10_q90.pt",
        device="cpu",
        dtype="float32",
    )


@torch.inference_mode()
def encode_images(v, rows, device, batch):
    v.model.image_encoder.to(device)
    v.model.image_projector.to(device)
    props = v.prototypes
    vectors = []
    sims = []
    for start in range(0, len(rows), batch):
        records = rows[start : start + batch]
        images = []
        for r in records:
            with Image.open(ROOT / r["crop_path"]) as im:
                images.append(v.transform(im.convert("RGB")))
        x = torch.stack(images).to(device)
        # Upstream encode_image normalizes internally. score_crops normalizes again.
        f = F.normalize(v.model.encode_image(x), dim=-1).cpu()
        ids = torch.tensor([v.char_to_index.get(r["char"], -1) for r in records])
        score = torch.einsum("nd,nkd->nk", f, props[ids])
        score[ids < 0] = torch.nan
        sims.append(score.numpy())
        vectors.append(f.numpy())
        if start % 1024 == 0:
            print(start + len(records), flush=True)
    return np.concatenate(vectors), np.concatenate(sims)


def save_scores(v, rows, sim):
    output = ROOT / "scores.tmp"
    report = []
    with output.open("w") as fp:
        for r, s in zip(rows, sim, strict=True):
            valid = np.isfinite(s).all()
            error = float(1.0 - s.max()) if valid else None
            record = {
                name: r[name] for name in ("row", "sample_id", "image_id", "char")
            }
            record.update(
                error_score=error,
                threshold=v.threshold,
                pred_render_error=bool(valid and error > v.threshold),
                covered=bool(valid),
            )
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=fp)
            report.append(
                dict(record, render_error=r["render_error"], scored=bool(valid))
            )
    output.replace(ROOT / "scores.jsonl")
    stats = metrics(report)
    (ROOT / "metrics.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


@torch.inference_mode()
def encode_target(v, rows):
    ids = IDSDictionary.load(DEFAULT_DATA_DIR)
    vocabulary = ids.token2id
    targets, rev = np.unique([r["char"] for r in rows], return_inverse=True)
    seqs = []
    available = []
    for char in targets:
        tokens = ids.char_to_ids.get(char, "").split()
        available.append(
            bool(tokens) and len(tokens) <= 28 and all(t in vocabulary for t in tokens)
        )
        encoded = (
            [vocabulary["[CLS]"]]
            + [vocabulary.get(t, vocabulary["[UNK]"]) for t in tokens[:28]]
            + [vocabulary["[SEP]"]]
        )
        seqs.append(encoded + [vocabulary["[PAD]"]] * (30 - len(encoded)))
    features = torch.cat(
        [v.model.encode_text(x) for x in torch.tensor(seqs, dtype=torch.long).split(64)]
    ).numpy()
    ok = np.array(available)
    features[~ok] = np.nan
    return features[rev], ok[rev]


def main(device, batch):
    torch.set_num_threads(4)
    rows = [json.loads(s) for s in (ROOT / "manifest.jsonl").read_text().splitlines()]
    v = load_verifier()
    vector, sim = encode_images(v, rows, device, batch)
    assert vector.shape == (7127, 1024) and np.isfinite(vector).all()
    mask = np.array([r["char"] in v.char_to_index for r in rows])
    assert np.array_equal(np.isfinite(sim).all(1), mask)
    save_scores(v, rows, sim)
    keys = np.array([r["sample_id"] for r in rows])
    proto = np.full(vector.shape, np.nan, dtype=np.float32)
    nearest = np.full(len(rows), -1, dtype=np.int16)
    nearest[mask] = sim[mask].argmax(1)
    target_index = np.array([v.char_to_index.get(r["char"], -1) for r in rows])
    proto[mask] = v.prototypes.numpy()[target_index[mask], nearest[mask]]
    values = {
        "sample_id": keys,
        "image_embedding": vector,
        "prototype_similarities": sim,
        "nearest_prototype_embedding": proto,
        "nearest_prototype_index": nearest,
        "covered": mask,
    }
    np.savez(ROOT / "visual.npz", **values)
    target, valid = encode_target(v, rows)
    np.savez(
        ROOT / "embedding.tmp.npz",
        **values,
        target_embedding=target,
        target_available=valid,
    )
    (ROOT / "embedding.tmp.npz").replace(ROOT / "embeddings.npz")
    print("target rows", valid.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    p.add_argument("--batch", default=64, type=int)
    a = p.parse_args()
    main(a.device, a.batch)
