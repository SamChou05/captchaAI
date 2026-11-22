"""Load released OOD rankings and specialist outputs, with independent pixel features."""

import csv
import gzip
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.stats import rankdata

ROOT = Path(
    os.environ.get("RESTORATION_CACHE", "/private/tmp/lab-first/compression")
).resolve()
HERE = Path(__file__).resolve().parent
REV = "1dd4c309a285a976ff1e832418cf5b7e3ce6c82b"
MODEL = "4f7b74597275c9b711c5bd8f0cfd51c5fa711e89"
DATA_URL = f"https://huggingface.co/datasets/casyssong/RefSR-18K/resolve/{REV}/"
MODEL_URL = f"https://huggingface.co/casyssong/RefReward-SR/resolve/{MODEL}/checkpoint-1200/checkpoint-1200_stats.csv"
A, B = np.triu_indices(4, 1)


def rows(name):
    p = ROOT / "refs" / name
    if not p.exists():
        url = MODEL_URL if name == "model.csv" else DATA_URL + name.replace("__", "/")
        with urlopen(url, timeout=45) as r:
            content = r.read()
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(content)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == HASHES[name]
    with p.open(encoding="gb18030") as f:
        out = list(csv.DictReader(f))
    assert len(out) == 200
    ids = [int(r["Subdirectory"]) for r in out]
    assert ids == sorted(set(ids))
    if name != "model.csv":
        assert ids == list(range(1, 201))
    assert all(
        [r[f"Image{i}"] for i in (1, 2, 3, 4)] == ["HR_" + c + ".png" for c in "ABCD"]
        for r in out
    )
    return out


def cols(table, prefix):
    return np.array(
        [[float(r[prefix + str(i)] or 0) for i in (1, 2, 3, 4)] for r in table]
    )


def load(*, extended=False):
    judges = rows("model.csv")
    gt = rows("test_out_domain.csv")
    ranks = np.stack(
        [cols(rows(f"raw-out-domain__rankings{i}.csv"), "Total") for i in (1, 2, 3)], 1
    )
    assert np.allclose(ranks.mean(1), cols(gt, "AvgRank"))
    assert np.array_equal(rankdata(ranks.mean(1), axis=1), cols(gt, "FinalRank"))
    assert np.array_equal(cols(judges, "gt_rank"), cols(gt, "FinalRank"))
    scores = cols(judges, "score")
    pred = rankdata(-scores, axis=1)
    assert np.array_equal(pred, cols(judges, "pred_rank"))
    agreement = (
        np.sign(scores[:, A] - scores[:, B])
        == np.sign(cols(gt, "FinalRank")[:, B] - cols(gt, "FinalRank")[:, A])
    ).mean(1)
    assert np.allclose(agreement, [float(v["agreement_id"]) for v in judges])
    with gzip.open(HERE / "automatic.csv.gz", "rt") as f:
        metrics = list(csv.DictReader(f))
    assert [(int(m["group"]), m["slot"]) for m in metrics] == [
        (i, c) for i in range(1, 201) for c in "ABCD"
    ]
    pixel = {
        k: np.array([float(m[k]) for m in metrics]).reshape(200, 4)
        for k in metrics[0]
        if k not in ("group", "slot", "source_hash")
    }
    groups = [v["source_hash"] for v in metrics[::4]]
    assert len(set(groups)) == 200
    fold = np.empty(200, dtype=int)
    fold[np.argsort(groups)] = np.arange(200) % 5
    features = [
        scores,
        -pred,
        cols(judges, "local_score"),
        np.log(pixel["bytes"]),
        pixel["texture"],
        pixel["milo_lr"],
        pixel["mse_lr"],
    ]
    if extended:
        with (HERE / "specialists" / "features.csv").open() as f:
            extra = list(csv.DictReader(f))
        for field in ("group", "slot", "source_hash"):
            assert [r[field] for r in extra] == [r[field] for r in metrics]
        for field in ("rqi_lr", "musiq", "topiq_nr"):
            values = np.array([float(r[field]) for r in extra]).reshape(200, 4)
            assert np.isfinite(values).all()
            features.append(values)
    priv = [*features, pixel["milo_gt"], pixel["mse_gt"], pixel["pristine"]]

    def differences(fs):
        xx = np.stack(fs, -1)
        return xx[:, A] - xx[:, B]

    assert ranks.shape == (200, 3, 4)
    votes = np.sign(ranks[:, :, B] - ranks[:, :, A]).transpose(0, 2, 1)
    top2 = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    best = (A == top2.min(1)[:, None]) & (B == top2.max(1)[:, None])
    assert np.all(best.sum(1) == 1)
    return {
        "feat": differences(features),
        "priv": differences(priv),
        "votes": votes,
        "fold": fold,
        "ranks": ranks,
        "best": best,
        "pristine": pixel["pristine"].any(1),
        "score": scores,
        "agreement": agreement,
    }


HASHES = {
    "model.csv": "dce242aaeb2cc7f23634388b9ae87291ceff55000488f256d263e519511eec87",
    "test_out_domain.csv": "b25851b42752c602afbd4029febf885ce3f50fc7b4d347c2537dabfc8bee3876",
    "raw-out-domain__rankings1.csv": "d005f0c2215ed55e0a23d00f5d80ea714b432306055e26a65fd2cd1f85867c90",
    "raw-out-domain__rankings2.csv": "fdff580b9ad378cbbf439ac7844ce8b163d08e5fb640eed371e97e6bc9d68a86",
    "raw-out-domain__rankings3.csv": "377dd4c79af39c234ccb8af26537f30f3990dcc1543c8d38f05f01699a2361a6",
}
