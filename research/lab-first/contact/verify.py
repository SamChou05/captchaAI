"""Audit the source manifests, group splits and held-out score numerators."""

import gzip
import hashlib
import json

import numpy as np

from compare import assist, inputs, rows
from fetch import ROOT, events, images, manifest, path
from transfer import kernel, plans


def main():
    records = events()
    assert len(records) == len({r["id"] for r in records}) == 132
    hashes = json.loads(gzip.decompress((ROOT / "gallery_hashes.json.gz").read_bytes()))
    clips = []
    times = []
    for e in records:
        name = e["id"] + "/manifest.json"
        assert hashlib.sha256(path(name).read_bytes()).hexdigest() == hashes[name]
        m = manifest(e["id"])
        assert m["event"] == e["id"]
        assert m["action"]
        assert len(images(m)) == 16
        times.append((m["contact"] - m["observation"]) / m["fps"])
        if "contact_obj_bbox" in m["anchors"][str(m["observation"])]:
            clips.append(m)
    assert np.allclose(times, 0.5)
    d = inputs()
    assert len(clips) == len(d["id"]) == 123
    for source in ("molmo", "qwen"):
        x = rows(ROOT / (source + ".jsonl"))
        assert set(x) == set(d["id"]) and all(r["parsed"] for r in x.values())
    idx = {(k.split("_")[0], f) for k, f in zip(d["id"], d["fold"], strict=True)}
    assert len(idx) == 119
    a, _ = assist(d)
    expected = json.loads((ROOT / "assistance.json").read_text())["all"]["scores"]
    for name in a:
        err = np.linalg.norm(a[name] - d["y"][:, 1], axis=1)
        assert [int(sum(err <= 0.01)), int(sum(err <= 0.05))] == expected[name]["hits"]
    # Compute the simple translated-pair control directly in original coordinates.
    hits = 0
    for m in clips:

        def point(stage, which, m=m):
            xy = m["anchors"][str(m[stage])]["contact_" + which]
            return np.array([xy["x"], xy["y"]])

        shift = point("observation", "thumb") - point("contact", "thumb")
        delta = shift + point("contact", "index") - point("observation", "index")
        hits += np.linalg.norm(delta) <= 0.01 * np.hypot(m["width"], m["height"])
    assert hits == 89
    # Hold-out changes to the hidden *index* cannot affect predictions for its fold.
    copy = {**d, "y": d["y"].copy()}
    mask = d["fold"] == 1
    copy["y"][mask, 1] += 0.15
    b, _ = assist(copy)
    for name in ["auto", "human"]:
        np.testing.assert_allclose(a[name][mask], b[name][mask])
    copy["y"][mask, 0] += 0.15
    b, _ = assist(copy)
    np.testing.assert_allclose(a["auto"][mask], b["auto"][mask])
    # Future-label estimates, terminal coordinates and hidden labels are absent
    # from the image-only inference kernel.
    fields = ["id", "center", "box", "molmo", "qwen", "verb"]
    available = {k: d[k] for k in fields}
    np.testing.assert_array_equal(kernel(d)[0], kernel(available)[0])
    seen = np.zeros((100, len(d["id"])), int)
    for run, test, donor in plans(d):
        assert len(set(donor)) == 32 and not set(d["video"][donor]) & set(
            d["video"][test]
        )
        seen[run, test] += 1
    assert np.all(seen == 1)
    print(
        "Verified 132 manifests, 123 eligible events, 119 grouped videos, 246 model outputs, all contact counts and 500 train/test allocations."
    )


if __name__ == "__main__":
    main()
