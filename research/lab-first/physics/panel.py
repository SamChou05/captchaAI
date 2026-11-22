"""Select a blinded within-generator panel independent of observed winners."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cases import pool


def gather(cases, pos):
    rng = np.random.default_rng(67490)
    byscene = defaultdict(list)
    for r in cases:
        if len(r["matches"][0]) >= 5 and len(r["matches"][1]) >= 2:
            byscene[r["scene"]].append(r)
    selected = []
    for group in byscene.values():
        choices = rng.permutation(len(group))
        seen = set()
        for k in choices:
            if len(seen) >= 2:
                break
            r = group[k].copy()
            if r["model"] in seen:
                continue
            seen.add(r["model"])
            if rng.integers(2):
                r["a"], r["b"] = r["b"], r["a"]
            anchors = r.pop("matches")
            anchor = int(rng.choice(anchors[0]))
            r["anchor"] = anchor
            r["input"] = [pos[r[name]][0][anchor] for name in ["a", "b"]]
            for mode, key in enumerate(["blind", "referenced"]):
                others = [int(i) for i in anchors[mode] if i != anchor]
                r[key] = [
                    [j, pos[r["a"]][mode][j], pos[r["b"]][mode][j]] for j in others
                ]
            selected.append(r)
    rng.shuffle(selected)
    for ix, r in enumerate(selected):
        r["case"] = ix
        r["order"] = rng.permutation([r["a"], r["b"], r["anchor"]]).tolist()
    return selected


if __name__ == "__main__":
    d, records, pos = pool()
    panel = gather(records, pos)
    print(len(panel))
    data = [r["order"] for r in panel]
    wanted = sorted({j for r in panel for j in [*r["order"], r["ref"]]})
    manifest = {str(j): d["paths"][j] for j in wanted}
    Path("wanted.json").write_text(json.dumps(manifest))
    Path("order.json").write_text(json.dumps(data))
    Path("panel.json").write_text(json.dumps(panel))
