"""Validate and collect the blinded control scores, keyed by original clip ID."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import ARMS, ROOT, atomic, manifest


def write_rows(name, items):
    atomic(ROOT / name, "".join(json.dumps(z, allow_nan=False) + "\n" for z in items))


def reader(scores, arm):
    mapping = json.loads((ROOT / f"key_{arm}.json").read_text())
    keys = [i for i, uid in mapping.items() if uid in scores]
    path = ROOT / f"packet_{arm}" / "answers.csv"
    if path.is_file():
        with path.open() as f:
            pairs = list(csv.reader(f))
        assert [i for i, _ in pairs] == keys
        rating = {mapping[i]: int(score) for i, score in pairs}
    else:
        # Retain the recorded, subjective read when recomputing automated models.
        saved = json.loads(Path(__file__).with_name("scores.json").read_text())
        rating = {uid: s[f"codex_{arm}"] for uid, s in saved.items()}
    assert set(rating) == set(scores)
    for uid, v in rating.items():
        assert 1 <= v <= 5
        scores[uid][f"codex_{arm}"] = v
    write_rows(f"codex_{arm}.jsonl", [{"id": k, "score": rating[k]} for k in scores])


def main():
    scores = {s["id"]: {} for s in manifest()}
    assert len(scores) == 180
    arrays = {"id": np.array(list(scores))}
    for arm in ARMS:
        reader(scores, arm)
        path = ROOT / f"qwen_{arm}.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert list(scores) == [r["id"] for r in rows]
        arrays[arm] = np.array([r["p"] for r in rows], dtype=np.float32)
        for r in rows:
            p = np.array(r["p"])
            assert (
                p.shape == (5,)
                and np.isfinite(p).all()
                and min(p) >= 0
                and np.isclose(sum(p), 1)
            )
            assert np.isclose(p @ np.arange(1, 6), r["score"])
            scores[r["id"]][f"qwen_{arm}"] = r["score"]
    raws = []
    vectors = []
    for k, record in scores.items():
        with np.load(ROOT / f"phyprobe/{k}.npz") as info:
            assert info["size"] == 480 and info["indices"].tolist() == [0, 49, 99, 148]
            assert Path(info["path"].item()).stem == k
            z = info["features"]
            assert z.shape == (3840,) and np.isfinite(z).all()
            vectors.append(z)
            raw = float(info["raw"])
            v = float(1 - info["score"])
            assert np.isfinite(raw) and v == 1 - np.clip(raw, 0, 1)
        raws.append({"id": k, "raw": raw, "score": v})
        record.update(phyprobe=v, phyprobe_raw=raw)
    np.savez_compressed(ROOT / "qwen_probabilities.npz", **arrays)
    write_rows("phyprobe.jsonl", raws)
    np.savez_compressed(
        ROOT / "phyprobe_features.npz",
        id=np.array(list(scores)),
        features=np.stack(vectors),
    )
    atomic(ROOT / "scores.json", json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print("verified", len(scores))


if __name__ == "__main__":
    main()
