"""Select new cases based only on available comparisons in both human conditions."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph import load


def key(uid):
    return hashlib.sha256(f"physics-extend-331:{uid}".encode()).digest()


def valid(t):
    a, b, c, d = t
    return a + b >= 5 and c + d >= 5


def component(edges, r):
    stack = [r]
    done = set()
    while stack:
        j = stack.pop()
        if j not in done:
            done.add(j)
            stack.extend(edges[j])
    return done


def sample():
    c, _, edges = load()
    seen = {j for row in json.loads(Path("cases.json").read_text()) for j in row}
    result = []
    matched = []
    order = json.loads(Path("order.json").read_text())
    for item in json.loads(Path("outcome.json").read_text()):
        scene = item["scene"]
        r = order[scene]
        opts = sorted(component(edges, r) - seen, key=key)
        nb = {i: {j for j, v in edges[i].items() if valid(v)} for i in opts}
        sets = []
        for i in opts:
            chosen = [i]
            while len(chosen) < 5:
                nxt = max(
                    (j for j in opts if j not in chosen),
                    key=lambda x: len(nb[x].intersection(chosen)),
                )
                chosen.append(nxt)
            chosen = sorted(chosen, key=key)
            pairs = [[r, a, b] for a, b in combinations(chosen, 2) if b in nb[a]]
            sets.append((chosen, pairs))
        best, pairs = max(sets, key=lambda u: len(u[1]))
        result.append({**item, "ids": best})
        matched.extend(pairs)
    clips = {i for q in result for i in q["ids"]}
    return result, matched, {str(j): c["paths"][j] for j in sorted(clips)}


if __name__ == "__main__":
    dest = Path("extended")
    for name, items in zip(["outcome", "cases", "wanted"], sample(), strict=True):
        (dest / (name + ".json")).write_text(json.dumps(items, indent=2) + "\n")
        print(name, len(items))
