"""Make small anonymous arrays sufficient to reproduce the opening-coverage study."""

import json

import numpy as np

from analysis import parse_model
from current import strategies


def board(name, model, old, j):
    b = np.load("state/" + name + ".npz")
    g = np.load("graph/" + name + ".npz")
    n = int((b["action"][0] >= 0).sum())
    act = b["action"][0, :n].astype(int)
    good = b["features"][0, :n, 0] > 0
    car = act // 9
    fixed, pos = g["fixed"], g["states"][0]
    possible = np.r_[act, np.arange(9) * 9 + 4, -1]
    isgood = np.r_[good, np.zeros(10, bool)]
    car_good = np.isin(possible // 9, car[good])
    preds = model[:2].astype(int)
    ix = np.array([np.flatnonzero(possible == v)[0] for v in preds])
    prior = np.stack([strategies(old, t, j, n)["strong"] for t in range(3)])
    raw = strategies(old, 0, j, n)["raw_endpoint"]
    rawmix = strategies(old, 0, j, n)["raw_endmix"]
    common = [len(car), len(set(car)), len(set(car[good])), int(g["left"][0]), model[2]]
    X = []
    for i, a in enumerate(possible):
        obj = a // 9
        mask = car == obj
        axis, line, size = fixed[obj]
        x, y = (line, pos[obj]) if axis else (pos[obj], line)
        ok = i < n
        moves = b["features"][0, i] if ok else np.zeros(b["features"].shape[-1])
        q = raw[i] if ok else 0
        mix = rawmix[i] if ok else 0
        X.append(
            np.r_[
                moves,
                q,
                mix,
                raw[mask].sum(),
                rawmix[mask].sum(),
                i == ix,
                preds // 9 == obj,
                car_good[i],
                isgood[i],
                mask.sum(),
                good[mask].sum(),
                obj == 8,
                size,
                axis,
                line,
                pos[obj],
                x,
                y,
                abs(x - 2.5) + abs(y - 2.5),
                not ok,
                a < 0,
                not ok and not mask.any(),
                common,
            ]
        )
    return dict(
        choices=possible,
        slide_good=isgood,
        car_good=car_good,
        model=ix,
        X=np.array(X),
        n=n,
        old=prior,
        endpoint=raw,
    )


def events(d, boards):
    data = list(map(json.loads, open("rush.jsonl")))
    panel = dict(zip(d["worker"], d["panel"]))
    people = set()
    records = set()
    ids = list(d["names"])
    attempts = []
    for e in sorted(data, key=lambda v: v["start_ms"]):
        worker = e["worker"]
        b = ids.index(e["id"])
        key = (worker, b, e["valid"])
        if key in records:
            continue
        records.add(key)
        cold = worker not in people
        people.add(worker)
        start = e["first_tap"]
        drag = e["raw"]
        code = -1
        touch = release = np.nan
        if start:
            touch = start[2] / 1000
            code = int(start[0]) * 9 + 4
            if drag:
                assert drag[0] == start[0]
                shift = drag[2] - drag[1]
                if abs(shift) >= 6:
                    assert not shift % 6
                    shift = shift // 6
                code += shift
                release = drag[4] / 1000
        match = np.flatnonzero(boards[b]["choices"] == code)
        assert len(match) == 1, (ids[b], start, drag)
        attempts.append(
            dict(
                worker=worker,
                board=b,
                panel=panel.get(worker, 3),
                cold=cold,
                retained=e["valid"],
                pick=int(match[0]),
                touch=touch,
                release=release,
                won=e["first_win"],
                surrender=e["end"] == "surrender",
            )
        )
    return {field: np.array([x[field] for x in attempts]) for field in attempts[0]}


def make():
    d = dict(np.load("trials.npz"))
    p = dict(np.load("players.npz"))
    m = parse_model(d)
    boards = [board(name, m[j], p, j) for j, name in enumerate(d["names"])]
    rows = events(d, boards)
    assert rows["cold"].sum() == 91

    def pad(v, shape):
        x = np.asarray(v)
        if not x.ndim:
            return x
        return np.pad(x, [(0, k - a) for k, a in zip(shape, x.shape)])

    shapes = {k: np.max([np.shape(v[k]) for v in boards], axis=0) for k in boards[0]}
    rows.update(
        {k: np.stack([pad(v[k], shapes[k]) for v in boards]) for k in boards[0]}
    )
    rows.update(names=d["names"], fold=d["fold"])
    assert np.all(rows["pick"] < rows["n"][rows["board"]] + 10)
    np.savez_compressed("starts.npz", **rows)


if __name__ == "__main__":
    make()
