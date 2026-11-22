"""Recompute findings and independently count the critical labels and decisions."""

import hashlib
import json
import subprocess
import sys
from collections import Counter

from data import ROOT, records, rows, valid


def extra():
    # Re-read all original ratings and compare the complete derived table.
    assert rows() == records()
    from pictures import synth

    originals = {}
    images = list(synth())
    for meta, im in images:
        if meta["kind"] == "control":
            originals[meta["target"], meta["font"]] = hashlib.sha256(
                im.tobytes()
            ).digest()
    equal = 0
    for meta, im in images:
        if meta["kind"] == "control":
            continue
        equal += (
            hashlib.sha256(im.tobytes()).digest()
            == originals[meta["target"], meta["font"]]
        )
    assert equal == 3
    print("Three synthetic edits exactly equal the clean raster.", flush=True)


def main():
    r = records()
    assert len({s["id"] for s in r}) == len(r) == 300
    assert Counter(Counter(x["target"] for x in r).values()) == {6: 50}
    assert sum(v["a_valid"] for v in r) == 235 and sum(v["a_match"] for v in r) == 186
    assert all(v["a_valid"] == valid(v["a_reading"]) for v in r)
    missing = [v for v in r if v["a_reading"] != v["viewer_reading"]]
    assert len(missing) == 23 and all(
        v["a_valid"] and v["group"] == "unaudited" and v["viewer_reading"] is None
        for v in missing
    )
    assert sum(v["target"] == v["viewer_reading"] for v in r) == 165
    fresh = [v for v in r if v["group"] == "unaudited"]
    assert len(fresh) == 44 and len({v["target"] for v in fresh}) == 24
    assert sum(v["a_valid"] == v["b_valid"] for v in fresh) == 43
    assert sum(v["a_match"] == v["b_match"] for v in fresh) == 44
    assert sum(v["a_valid"] == v["b_match"] for v in fresh) == 42
    assert all(("font" in v) == (v["group"] != "unaudited") for v in r)
    assert len([v for v in r if "b_valid" in v]) == 87

    def parts(v):
        if not valid(v):
            return [""] * 3
        import unicodedata

        return list(unicodedata.normalize("NFD", v)) + ["."]

    hits = groups = 0
    for t in {v["target"] for v in fresh}:
        pool = [v for v in fresh if v["target"] == t]
        if len(pool) < 2:
            continue
        score = [
            sum(
                parts(v[s])[j] == parts(t)[j]
                for j in range(3)
                for s in ["clova_reading", "easyocr_reading", "paddleocr_reading"]
            )
            for v in pool
        ]
        assert all(
            v["b_match"] == any(u["b_match"] for u in pool)
            for v, x in zip(pool, score, strict=True)
            if x == max(score)
        )
        groups += 1
        hits += any(v["b_match"] for v in pool)
    assert (hits, groups) == (8, 11)
    meta = json.loads((ROOT / "visual_manifest.json").read_text())
    authentic = [v["original"] for v in meta if "original" in v]
    assert len(authentic) == len(set(authentic)) == 11 and set(authentic).isdisjoint(
        v["id"] for v in fresh
    )
    if "--sources" in sys.argv:
        extra()
    for script in (
        "provenance",
        "analysis",
        "learning",
        "choose",
        "acceptance",
        "vision",
    ):
        subprocess.run(
            [sys.executable, script + ".py", "--check"],
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
        print("reproduced", script, flush=True)


if __name__ == "__main__":
    main()
