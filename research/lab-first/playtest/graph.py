"""Enumerate the small, reversible sliding-block puzzle graphs in the published study."""

import json
from collections import deque
from os import environ
from pathlib import Path

import numpy as np

root = Path(environ.get("RUSH_DATA", ".")) / "problems"
red = 8


def board(path):
    cars = sorted(
        json.load(path.open())["cars"],
        key=lambda r: int(r["id"]) if r["id"] != "r" else red,
    )
    fixed = []
    seq = []
    for c in cars:
        vertical = c["orientation"] == "vertical"
        y, x = divmod(c["position"], 6)
        fixed.append((vertical, x if vertical else y, c["length"]))
        seq.append(y if vertical else x)
    assert len(cars) == 9 and not fixed[red][0] and fixed[red][2] == 2
    return fixed, tuple(seq)


def bitset(fixed):
    book = []
    shifts = []
    for vertical, place, length in fixed:
        mask = []
        for i in range(7 - length):
            cells = [
                p * 6 + place if vertical else place * 6 + p
                for p in range(i, i + length)
            ]
            mask.append(sum(1 << c for c in cells))
        book.append(mask)
        shifts.append(
            [
                [list(range(i - 1, -1, -1)), list(range(i + 1, len(mask)))]
                for i in range(len(mask))
            ]
        )
    return book, shifts


def build(path):
    fixed, start = board(path)
    book, shifts = bitset(fixed)
    keys = [start]
    states = {start: 0}
    dst = []
    act = []
    offsets = [0]
    dist = [0]
    goals = deque()
    stop = [
        sum(1 << (fixed[red][1] * 6 + k) for k in range(x + 2, 6)) for x in range(5)
    ]
    for j, state in enumerate(keys):
        occupancy = sum(b[i] for b, i in zip(book, state))
        if not (occupancy & stop[state[red]]):
            goals.append(j)
        for i, v in enumerate(state):
            busy = occupancy ^ book[i][v]
            for choices in shifts[i][v]:
                for val in choices:
                    if busy & book[i][val]:
                        break
                    nxt = state[:i] + (val,) + state[i + 1 :]
                    if nxt not in states:
                        states[nxt] = len(keys)
                        keys.append(nxt)
                        dist.append(dist[j] + 1)
                    dst.append(states[nxt])
                    act.append(i * 9 + 4 + val - v)
        offsets.append(len(dst))
    remaining = [-1] * len(keys)
    for j in goals:
        remaining[j] = 0
    while goals:
        j = goals.popleft()
        for i in dst[offsets[j] : offsets[j + 1]]:
            if remaining[i] < 0:
                remaining[i] = remaining[j] + 1
                goals.append(i)
    assert min(remaining) == 0 and remaining[0] == int(path.stem.split("_")[-1]) - 2
    out = dict(
        states=np.array(keys, "int8"),
        fixed=np.array(fixed, "int8"),
        dst=np.array(dst, "int32"),
        act=np.array(act, "int8"),
        offsets=np.array(offsets, "int32"),
        from_start=np.array(dist, "int8"),
        left=np.array(remaining, "int8"),
    )
    return out


if __name__ == "__main__":
    root2 = Path("graph")
    root2.mkdir(exist_ok=True)
    for p in sorted(root.glob("*.json")):
        a = build(p)
        np.savez_compressed(root2 / (p.stem + ".npz"), **a)
        print(p.stem, len(a["states"]), int(a["left"][0]), flush=True)
