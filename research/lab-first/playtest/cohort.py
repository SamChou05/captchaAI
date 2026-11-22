import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def assignment(rows, ids):
    workers = sorted(set(v["worker"] for v in rows))
    M = np.zeros((len(workers), len(ids)))
    for r in rows:
        M[workers.index(r["worker"]), r["board"]] = 1
    mass = np.zeros((3, len(ids)))
    idx = np.zeros(len(workers), "int8")
    for j in np.argsort(-M.sum(1)):
        p = np.argmin(mass @ M[j])
        mass[p] += M[j]
        idx[j] = p
    return dict(zip(workers, idx))


def group(ids):
    lengths = np.array([int(name.split("_")[-1]) - 2 for name in ids])
    fold = np.full(len(ids), -1)
    for l in set(lengths):
        group = np.flatnonzero(lengths == l)
        order = sorted(
            group,
            key=lambda i: hashlib.sha256(("board-138-" + ids[i]).encode()).hexdigest(),
        )
        for k, j in enumerate(order):
            fold[j] = k % 3
    return fold


def raw():
    trace = json.load(open("traces.json"))
    names = sorted(trace)
    output = []
    prior = {}
    for level, key in enumerate(names):
        f = dict(np.load(Path("state", key + ".npz")))
        map_ = {v: i for i, v in enumerate(f["id"])}
        L = int(f["left"][0])
        for game in trace[key]:
            if not (game["valid"] and game["usable"]):
                continue
            raw = game["raw"]
            first = -1
            piece = -1
            time = np.nan
            touch = np.nan
            if raw:
                piece = raw[0]
                touch = raw[3] / 1000
                time = raw[4] / 1000
                if raw[1] != raw[2]:
                    first = game["trajectory"][0][1]
                    assert f["action"][0, first] // 9 == piece
                    assert game["trajectory"][0][-1] == raw[4]
            tr = game["trajectory"]
            win = game["first_win"]
            assert game["reachable"] == win
            output.append(
                dict(
                    board=level,
                    id=key,
                    order=game["order"],
                    worker=game["worker"],
                    first=first,
                    piece=piece,
                    touch=touch,
                    elapsed=time,
                    solved=win,
                    success_time=game["ms_to_win"] / 1000 if win else np.nan,
                    eventual=game["won"],
                    skip=game["end"] == "surrender",
                    restart=game["end"] in ("restart", "start"),
                    length=L,
                    shortest=win and len(tr) == L,
                    plus2=win and len(tr) <= L + 2,
                    efficiency=(L / len(tr) if win else 0.0),
                    opt=bool(first >= 0 and f["features"][0, first, 0] > 0),
                    optimal_car=bool(
                        piece >= 0
                        and np.any(
                            (f["action"][0] // 9 == piece)
                            & (f["features"][0, :, 0] > 0)
                        )
                    ),
                )
            )
            prior[len(output) - 1] = [[map_[k], m] for k, m, n, a, b in tr]
    assignment_ = assignment(output, names)
    data = {k: np.array([v[k] for v in output]) for k in output[0]}
    data.update(
        names=np.array(names),
        fold=group(names),
        panel=np.array([assignment_[v["worker"]] for v in output]),
    )
    return data, prior


def seconds(rows):
    a = np.array(rows, dtype=float)
    median = np.nanmedian(a)
    assert median > 0
    return dict(
        median=float(median),
        complete={str(k): float(np.mean(a <= k)) for k in (1, 2, 3, 5, 10)},
    )


def info(d):
    vals = {}
    keep = np.ones(len(d["worker"]), bool)
    groups = {"all": keep, "first": d["order"] == 0, "later": d["order"] > 0}
    for l in [5, 9, 12, 14]:
        groups[f"length_{l}"] = d["length"] == l
    for name, mask in groups.items():
        a = d["first"][mask]
        v = dict(
            n=int(mask.sum()),
            workers=len(set(d["worker"][mask])),
            valid=float((a >= 0).mean()),
            noop=float(np.mean((a == -1) & (d["piece"][mask] >= 0))),
            empty=float(np.mean(d["piece"][mask] == -1)),
        )
        for x in [
            "solved",
            "shortest",
            "plus2",
            "eventual",
            "skip",
            "restart",
            "opt",
            "optimal_car",
        ]:
            v[x] = float(d[x][mask].mean())
        v["pick"] = seconds(d["touch"][mask])
        v["release"] = seconds(d["elapsed"][mask])
        v["optimal_release"] = {
            str(t): float(np.mean((d["elapsed"][mask] <= t) & d["opt"][mask]))
            for t in (1, 2, 3, 5, 10)
        }
        v["successful_trial_seconds"] = float(np.nanmedian(d["success_time"][mask]))
        vals[name] = v
    return vals


if __name__ == "__main__":
    d, p = raw()
    np.savez_compressed("trials.npz", **d)
    with gzip.open("actions.json.gz", "wt") as f:
        json.dump(p, f)
    stats = info(d)
    print(json.dumps(stats, indent=2, allow_nan=False))
