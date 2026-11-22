"""Construct historical conditional kernels on target Sora clips, without using target votes."""

import hashlib
from pathlib import Path
import sys

import numpy as np
from assemble import kernel, rows
from transfer import std


def old_scorer(K, y, labels, test):
    # Conditioning on historical observations yields a posterior mean and kernel.
    # New-source ridge with this prior equals fitting jointly with three intercepts.
    ix = np.concatenate(labels)
    cross = K[:, ix].copy()
    start = 0
    yy = np.zeros(len(ix))
    for group in labels:
        span = slice(start, start + len(group))
        cross[:, span] -= cross[:, span].mean(axis=1, keepdims=True)
        yy[span] = std(y[group])
        start += len(group)
    gram = cross[ix].copy()
    start = 0
    for group in labels:
        span = slice(start, start + len(group))
        gram[span] -= gram[span].mean(axis=0)
        start += len(group)
    points = cross[test]
    transform = np.linalg.solve(gram + np.eye(len(ix)), points.T).T
    pred = transform @ yy
    posterior = K[np.ix_(test, test)] - transform @ points.T
    assert np.allclose(posterior, posterior.T)
    return pred, posterior


def read_features(root, ids):
    d = np.load(root / "dino.npz")
    feats = dict(zip(d["id"], d["feature"], strict=True))
    return np.stack([feats[v] for v in ids])


def build(root, vp, sora, target):
    old = np.load(root / "study.npz")
    vf = (
        (old["dataset"] == "vf") & (old["source"] == "test") & (old["family"] != "sora")
    )
    pv = (old["dataset"] == "vp") & (old["source"] == "train")
    assert vf.sum() == 127 and pv.sum() == 128
    ids = list(old["id"][vf]) + list(old["id"][pv])
    videos = rows(root / "data/manifest.jsonl") + rows(vp / "data/manifest.jsonl")
    links = {r["id"]: r for r in videos}
    scene = lambda r: " ".join(r.get("prompt", r.get("caption")).casefold().split())
    target_rows = [
        r for r in rows(sora / "manifest.jsonl") if r["id"] in set(target["ids"])
    ]
    assert len(target_rows) == 180
    assert not ({scene(links[k]) for k in ids} & {scene(r) for r in target_rows})
    actual = {
        hashlib.sha256(
            ((root if i < 127 else vp) / "data" / links[k]["path"]).read_bytes()
        ).hexdigest()
        for i, k in enumerate(ids)
    }
    assert len(actual) == 255
    assert not (actual & {r["sha256"] for r in target_rows})
    scores = dict(zip(target["rating_names"], target["ratings"].T))
    z = np.column_stack(
        [np.r_[old[k][vf], old[k][pv], scores[k + "_full"]] for k in ["qwen", "codex"]]
    )
    x = np.vstack(
        [
            read_features(root, ids[:127]),
            read_features(vp, ids[127:]),
            read_features(sora, target["ids"]),
        ]
    )
    dino = kernel(x).astype(float)
    # The parent normalizes by block in exactly this way.
    assert np.allclose(dino[-180:, -180:], target["dino"], atol=2e-6)
    y = np.r_[old["pc"][vf], old["pc"][pv], np.zeros(180)]
    vfi = np.arange(127)
    vpi = np.arange(127, 255)
    si = np.arange(255, 435)
    output = {"ids": target["ids"], "old_ids": np.array(ids)}
    for source, sets in [("vf", [vfi]), ("vp", [vpi]), ("both", [vfi, vpi])]:
        train = np.concatenate(sets)
        value = (z - z[train].mean(0)) / z[train].std(0)
        combined = dino + (value @ value.T) / 2
        for f, K in [("dino", dino), ("joint", combined)]:
            pred, posterior = old_scorer(K, y, sets, si)
            output[f"{source}_{f}"] = pred
            if source == "both":
                output[f"posterior_{f}"] = posterior
                # Independently check the conditional update against the full system.
                from transfer import predict

                if f == "joint":
                    hist = np.r_[vfi, vpi]
                    outputs = np.column_stack(
                        [(y[hist] >= 4).astype(float), (y[hist] - 1) / 4]
                    )
                    predp = predict(K, [hist], outputs)
                    absolute = np.clip(
                        predp[si] + outputs.mean(0) - predp[hist].mean(0), 0, 1
                    )
                    output["positive_history"] = absolute[:, 0]
                    output["soft_history"] = absolute[:, 1]
                tr = np.arange(128)
                probe = np.sin(tr)
                pooled = predict(
                    K, [vfi, vpi, si[tr]], np.r_[std(y[vfi]), std(y[vpi]), probe]
                )[si]
                new = pred + predict(posterior, [tr], probe - pred[tr])
                assert np.allclose(pooled, new, atol=2e-5)
    qs = {v["id"]: sum(v["p"][3:]) for v in rows(sora / "controls/qwen_full.jsonl")}
    output["qwen_positive"] = np.array([qs[k] for k in target["ids"]])
    return output


if __name__ == "__main__":
    vp, sora, dataset = map(Path, sys.argv[1:])
    output = build(Path("."), vp, sora, dict(np.load(dataset)))
    np.savez_compressed("history.npz", **output)
