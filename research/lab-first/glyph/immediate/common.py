"""Read aligned specialist evidence. A packet reader receives only rendered pairs."""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("GLYPH_CACHE", "/private/tmp/lab-first/glyph/specialist"))


def rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def groups(with_labels=False):
    grouped = defaultdict(list)
    manifest = rows(ROOT / "manifest.jsonl")
    scores = rows(ROOT / "scores.jsonl")
    assert len(manifest) == len(scores) == 7127
    score_map = {r["sample_id"]: r for r in scores}
    assert len(score_map) == len(scores)
    for i, m in enumerate(manifest):
        score = score_map.pop(m["sample_id"])
        r = {k: m[k] for k in ("sample_id", "image_id", "crop_path", "char", "rect")}
        s = score["error_score"]
        thresh = score["threshold"]
        r.update(
            row=i,
            score=s,
            threshold=thresh,
            covered=s is not None,
            flag=s is not None and s > thresh,
        )
        if s is not None:
            assert r["flag"] == score["pred_render_error"]
        if with_labels:
            r["y"] = int(m["render_error"])
        grouped[r["image_id"]].append(r)
    assert len(grouped) == 281

    # Sort by descending score. Stable sort retains annotation order on ties.
    def value(v):
        return -v["score"] if v["covered"] else float("inf")

    return {key: sorted(rs, key=value) for key, rs in grouped.items()}


def packet_order(key):
    return hashlib.sha256(("glyph-read-829376:" + key).encode()).digest()
