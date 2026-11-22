"""Replay numerical analyses and check provenance of every anonymized score."""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from itertools import combinations

import numpy as np

from common import CACHE, ROOT, build, records
from material import cases
from models import data, indexed


def check_sources():
    assert build() == records()
    import gzip

    meta = json.loads(gzip.decompress((ROOT / "material_counts.json.gz").read_bytes()))
    responses, sets, materials = cases(CACHE / "tables/mit0")
    assert meta["sets"] == sets.tolist() and materials == meta["materials"]
    assert meta["counts"] == responses.sum(3).astype(int).tolist()
    sources = json.loads((ROOT / "files.json").read_text())
    checked = 0
    for key, uri, sha, count in sources:
        file = CACHE / key
        if not file.exists():
            continue
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
        checked += 1
    print("Sources verified", checked)


def main():
    v, s, _l, ids, family, system = data()
    rows = records()
    assert len(rows) == len({r["name"] for r in rows}) == 460
    assert len(set(ids)) == 46 and len(set(family)) == 40 and len(set(system)) == 10
    assert (ids == family).sum() == 400
    assert Counter(Counter(ids).values()) == {10: 46}
    assert len(set(zip(ids, system, strict=True))) == 460
    expertise = {p for r in rows for p in r["expert"]}
    others = {p for r in rows for p in r["non_expert"]}
    assert len(expertise) == 3 and not expertise & others
    assert all(len(u["expert"]) == len(u["non_expert"]) == 3 for u in rows)
    for x in v.values():
        assert x.shape == (460,) and np.isfinite(x).all()
    assert s["gram"].shape == (460, 460)
    assert all(
        np.isfinite(r["seconds"]) and 9 < r["seconds"] < 11
        for r in indexed("omni.jsonl").values()
    )
    h = [
        entry[2]
        for entry in json.loads((ROOT / "files.json").read_text())
        if entry[0].startswith("audio/")
    ]
    assert len(h) == len(set(h)) == 460
    req = {r["prompt"]: r["text"] for r in rows}

    def text(p):
        return re.sub("[^a-z]", "", req[p].lower())

    assert all(text(a) == text(b) for a, b in zip(ids, family, strict=True))
    assert len({text(k) for k in ids}) == 40
    if "--sources" in sys.argv:
        check_sources()
    for name in ["material", "selection", "transfer", "peers"]:
        subprocess.run(
            [sys.executable, name + ".py", "--check"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        print("reproduced", name, flush=True)
    # Independent direct count of eligible linked comparisons.
    pairs = reviews = 0
    for key in set(family):
        use = [r for r in rows if r["prompt"] == key]
        for a, b in combinations(use, 2):
            who = set(a["non_expert"]) & set(b["non_expert"])
            pairs += bool(who)
            reviews += len(who)
    out = json.loads((ROOT / "selection.json").read_text())["fit"]["across"]
    assert (
        pairs == out["counts"]["pairs"] == 1800 and reviews == out["counts"]["reviews"]
    )


if __name__ == "__main__":
    main()
