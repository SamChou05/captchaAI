"""Freeze two measured comparison triangles per Physics-IQ scenario."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import load, triples


def draw():
    c, recorded, edges = load()
    cases = []
    order = []
    for real, items in triples(recorded, edges, 5, 5).items():
        key = lambda ab, real=real: hashlib.sha256(
            f"tri-7407-{real}-{ab}".encode()
        ).digest()
        seen = set()
        for a, b in sorted(items, key=key):
            if a not in seen and b not in seen:
                cases.append([real, a, b])
                seen.update((a, b))
            if len(seen) == 4:
                break
        order.append(real)
        assert len(seen) == 4
    return c, cases, order


if __name__ == "__main__":
    c, cases, order = draw()
    clips = sorted({i for triple in cases for i in triple})
    Path("wanted.json").write_text(
        json.dumps({str(i): c["paths"][i] for i in clips}, indent=2) + "\n"
    )
    Path("cases.json").write_text(json.dumps(cases) + "\n")
    Path("order.json").write_text(json.dumps(order) + "\n")
    print(len(order), len(cases), len(clips))
