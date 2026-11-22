"""Join recorded and generated videos by exact scene and direct comparisons."""

import gzip
import json
import os
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

REAL = "Real footage (Physics-IQ)"
FOLDER = Path(os.environ.get("PHYSICS_GRAPH", Path(__file__).resolve().parent.parent))
OMIT = r"\b(knife|blade|fire|burn\w*|candle\w*|matchstick\w*|matches|lit match|flame\w*|lighter|sparks?|ignite\w*|scissors|sharp\w*|arrow|shoot\w*|gun|explode\w*|break\w*|shatter\w*|crush\w*|burst\w*)\b"


def read(path):
    if path.exists():
        return json.loads(path.read_text())
    with gzip.open(str(path) + ".gz", "rt") as f:
        return json.load(f)


def load(root=FOLDER):
    c = read(root / "catalog.json")
    recorded = {
        i
        for i, (p, g) in enumerate(c["meta"])
        if c["models"][g] == REAL and not re.search(OMIT, c["scenes"][p], re.IGNORECASE)
    }
    edges = defaultdict(dict)
    for a, b, x, y, z, w in read(root / "counts.json"):
        assert c["meta"][a][0] == c["meta"][b][0]
        edges[a][b] = (x, y, z, w)
        edges[b][a] = (y, x, w, z)
    return c, recorded, edges


def triples(recorded, edges, n_min, require_ref):
    result = defaultdict(list)
    for real in sorted(recorded):
        candidates = [a for a, v in edges[real].items() if sum(v[:2]) >= n_min]
        for a, b in combinations(sorted(candidates), 2):
            v = edges[a].get(b, (0, 0, 0, 0))
            if sum(v[:2]) >= n_min and sum(v[2:]) >= require_ref:
                result[real].append((a, b))
    return result


if __name__ == "__main__":
    c, recorded, edges = load()
    for n_min in (1, 3, 5):
        for needed in (0, 1, 5):
            t = triples(recorded, edges, n_min, needed)
            nums = sorted(map(len, t.values()))
            print(n_min, needed, len(t), sum(nums), nums[:5])
    print(
        "real clips on disk",
        sum((FOLDER / "videos" / f"{r}.mp4").exists() for r in recorded),
        len(recorded),
    )
