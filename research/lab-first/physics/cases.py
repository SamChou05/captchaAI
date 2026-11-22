"""Identify matches with two same-model candidate clips and a common rival."""

import gzip
import json
import re
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REAL = "Real footage (Physics-IQ)"
SKIP = r"\b(knife|blade|fire|burn\w*|candle\w*|matchstick\w*|matches|lit match|flame\w*|lighter|sparks?|ignite\w*|scissors|sharp\w*|arrow|shoot\w*|gun|explode\w*|break\w*|shatter\w*|crush\w*|burst\w*)\b"


def read():
    with gzip.open("catalog.json.gz", "rt") as source:
        cat = json.load(source)
    with gzip.open("counts.json.gz", "rt") as source:
        e = np.array(json.load(source))
    meta = np.array(cat["meta"])
    a, b = e[:, :2].T
    _, scene = connected_components(
        coo_matrix((np.ones(len(a)), (a, b)), shape=(len(meta),) * 2), directed=False
    )
    output = defaultdict(list)
    pos = defaultdict(lambda: [{}, {}])
    truth = {}
    for i, (p, g) in enumerate(meta):
        sid = scene[i].item()
        label = cat["scenes"][p]
        if re.search(SKIP, label, re.I):
            continue
        if cat["models"][g] == REAL:
            assert sid not in truth
            truth[sid] = i
        else:
            output[(sid, int(p), int(g))].append(i)
    actual = set(truth.values())
    for i, j, x, y, b, c in e:
        if i in actual or j in actual:
            continue
        for mode, (q, r) in enumerate([(x, y), (b, c)]):
            if q + r >= 5:
                pos[i][mode][j] = [int(q), int(r)]
                pos[j][mode][i] = [int(r), int(q)]
    return cat, output, truth, pos


def pool():
    cat, output, truth, pos = read()
    cases = []
    for (scene, prompt, model), opts in sorted(output.items()):
        if scene not in truth:
            continue
        for a, b in combinations(opts, 2):
            matches = [sorted(set(x) & set(y)) for x, y in zip(pos[a], pos[b])]
            if len(matches[0]) < 3:
                continue
            cases.append(
                dict(
                    scene=scene,
                    prompt=prompt,
                    model=model,
                    a=a,
                    b=b,
                    ref=truth[scene],
                    matches=matches,
                )
            )
    return cat, cases, pos


if __name__ == "__main__":
    cat, listings, pos = pool()
    print("cases", len(listings), len(set(x["scene"] for x in listings)))
    for x, y in [(3, 0), (4, 1), (5, 2), (7, 4), (8, 6)]:
        ok = [
            r
            for r in listings
            if len(r["matches"][0]) >= x and len(r["matches"][1]) >= y
        ]
        pairs = Counter(r["scene"] for r in ok)
        print(x, y, len(ok), len(pairs), min(pairs.values(), default=0))
