"""Train frozen-feature ridge probes. External photo keys never enter a fit."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

DRAWS = 32
RIDGE = 0.0001
Y, X = np.mgrid[:24, :24]
GRID = np.stack([X, Y], axis=-1).reshape(-1, 2).astype(np.float32)
GRID = (GRID + 0.5) * (378 / 24)


def read(k):
    return json.loads(Path(k + ".json").read_text())


def targets(xy):
    d2 = ((np.asarray(xy)[:, None, :] - GRID[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-d2 / (2 * (378 / 24) ** 2)).astype(np.float32)


def coefficients(features, truth):
    x = features.reshape(-1, 1024)
    y = truth.reshape(len(x), -1)
    gram = x.T @ x
    gram[np.diag_indices(len(gram))] += RIDGE * len(x)
    return solve(gram, x.T @ y, assume_a="pos")


def pick(x, coefs):
    out = x.reshape(-1, 1024) @ coefs
    out = out.reshape(len(x), 576, -1)
    return GRID[out.argmax(axis=1)].transpose(1, 0, 2)


def main():
    features = np.load("features.npy").astype(np.float32)
    rows = read("manifest")
    cams = read("surface")
    train = [i for i, x in enumerate(rows) if x["category"] == "mesh"]
    test = [i for i, x in enumerate(rows) if x["category"] != "mesh"]
    ids = [rows[i]["id"] for i in train]
    assert ids == [f"m{i}v{j:02}" for i in range(5) for j in range(24)]
    matrices = np.array([cams["cameras"][k]["matrix"][:2] for k in ids])
    t = np.array([cams["cameras"][k]["t"][:2] for k in ids])
    human = np.array([cams["cameras"][ids[24 * i]]["truth"] for i in range(5)])
    multi = np.array(cams["multiview"])
    pairs = [
        [r for r in cams["pairs"] if r["both_visible"] and r["id"][1] == str(i)]
        for i in range(5)
    ]
    answers = [
        ("human_mesh", human),
        ("molmo_multi", multi),
        ("molmo_extreme", cams["local"]),
        ("molmo_aligned", cams["aligned"]),
    ]
    for i in range(5):
        v = multi.copy()
        v[i] = human[i]
        answers.append(("human_replace_" + str(i), v))

    rng = np.random.default_rng(12685)
    views = []
    for _ in range(DRAWS):
        drawn = [
            rng.choice([r for r in batch if r["scores"]["spout"] is not None])
            for batch in pairs
        ]
        views.append([ids.index(r["id"]) for r in drawn])
        for source in ["reference", "spout", "roma_spout"]:
            locations = np.array([r["scores"][source]["xyz"] for r in drawn])
            answers.append((source + "_pair", locations))
    names = []
    maps = []
    for name, xyz in answers:
        xy = np.einsum("nij,nj->ni", matrices, np.repeat(xyz, 24, axis=0)) + t
        maps.append(targets(xy))
        names.append(name)

    predictions = {
        r["id"]: r["xy"]
        for r in map(json.loads, Path("spout.jsonl").read_text().splitlines())
    }
    # Independently supervise each render. Missing points yield all-zero targets.
    maps.append(
        targets([predictions[k][0] if predictions[k] else [-1e4, -1e4] for k in ids])
    )
    names.append("molmo_independent")
    coefs = coefficients(features[train], np.stack(maps, axis=-1))
    all_pred = list(pick(features[test], coefs))

    # Same 3D target with only one of its first views supplied for training.
    y = maps[0]
    coef = np.hstack([coefficients(features[v], y[v]) for v in views])
    all_pred.extend(pick(features[test], coef))
    names.extend(["human_one_view"] * DRAWS)

    # Consistency-accepted pairs give a subset of the five assets.
    pool = [
        [
            r
            for r in batch
            if r["scores"]["spout"] and r["scores"]["spout"]["residual"] <= 0.05
        ]
        for batch in pairs
    ]
    valid = np.array([i for i, rs in enumerate(pool) if rs])
    sv = np.flatnonzero(np.isin(np.arange(120) // 24, valid))
    tmap = [maps[0][sv], maps[1][sv]]
    names.extend(["human_accepted_assets", "molmo_multi_accepted_assets"])
    for _ in range(DRAWS):
        xyz = np.array([rng.choice(pool[i])["scores"]["spout"]["xyz"] for i in valid])
        xy = np.einsum("nij,nj->ni", matrices[sv], np.repeat(xyz, 24, axis=0)) + t[sv]
        tmap.append(targets(xy))
        names.append("molmo_accepted_pair")
    coefs = coefficients(features[sv], np.stack(tmap, axis=-1))
    all_pred.extend(pick(features[test], coefs))

    names.append("molmo_direct")
    all_pred.append([predictions[rows[i]["id"]][0] for i in test])
    assert len(names) == len(all_pred)
    np.savez_compressed(
        "predictions.npz",
        names=names,
        xy=all_pred,
        draws=views,
        accepted=valid,
        test=[rows[i]["id"] for i in test],
    )


if __name__ == "__main__":
    main()
