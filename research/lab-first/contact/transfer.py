"""Compare 32 manual point labels against automatic labels on new scenes."""

import sys

import numpy as np
from scipy.spatial.distance import cdist

from compare import inputs, report, save
from fetch import CACHE, ROOT

N = 32
DRAWS = 100


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def export():
    with np.load(CACHE / "features.npz") as f:
        x = f["x"].astype(float)
        ids = f["ids"]
    n = x.shape[0]
    # CLS and four quadrants, normalized per token before concatenation.
    cells = x[:, 1:].reshape(n, 2, 7, 2, 7, -1).mean((2, 4)).reshape(n, 4, -1)
    z = np.concatenate(
        [unit(x[:, 0]), *(unit(cells[:, i]) for i in range(4))], axis=1
    ) / np.sqrt(5)
    K = z @ z.T
    np.savez_compressed(ROOT / "visual_kernel.npz", ids=ids, K=K)


def kernel(d):
    with np.load(ROOT / "visual_kernel.npz") as f:
        np.testing.assert_array_equal(f["ids"], d["id"])
        K = f["K"]
    midpoint = d["center"][:, 0]
    wh = np.ptp(d["box"], axis=1)
    size = np.maximum(0.02, wh.max(1))[:, None]
    x = np.column_stack(
        [(d[k] - midpoint) / size for k in ("qwen", "molmo")] + [wh / size]
    )
    K = (
        K
        + np.exp(-cdist(x, x, metric="sqeuclidean") * 2)
        + 0.3 * (d["verb"][:, None] == d["verb"][None, :])
    )
    return K, midpoint, size


def plans(d):
    rng = np.random.default_rng(6851)
    for f in range(5):
        test = np.where(d["fold"] == f)[0]
        train = np.where(d["fold"] != f)[0]
        assert not set(d["video"][test]) & set(d["video"][train])
        for draw in range(DRAWS):
            donor = rng.choice(train, N, replace=False)
            yield draw, test, donor


def choices(d):
    return {
        "human": d["y"][:, 0],
        "grid": d["object"][:, 0],
        "sift_local": d["sift_local"][:, 0],
        "backward": d["backward"][:, 0],
        "qwen": d["qwen"],
        "molmo": d["molmo"],
        "demo_median": np.median(
            [d[k][:, 0] for k in ["object", "scene", "sift", "sift_local", "backward"]],
            axis=0,
        ),
    }


def future(d):
    # No future inputs in the regression kernel or the image-only predictor.
    K, center, size = kernel(d)
    y = choices(d)
    targets = np.column_stack([np.clip((z - center) / size, -1, 1) for z in y.values()])
    predictions = np.empty((DRAWS, len(K), len(y), 2))
    for draw, test, donor in plans(d):
        co = np.linalg.solve(K[np.ix_(donor, donor)] + np.eye(N), targets[donor])
        res = (K[np.ix_(test, donor)] @ co).reshape(len(test), len(y), 2)
        predictions[draw, test] = res * size[test, None, :] + center[test, None, :]
    x = {k: predictions[:, :, j, :] for j, k in enumerate(y)}
    x.update({"box_center": center, "raw_qwen": d["qwen"], "raw_molmo": d["molmo"]})
    thumb = {k: np.linalg.norm(v - d["y"][:, 0], axis=-1) for k, v in x.items()}
    either = {
        k: np.linalg.norm(v[..., None, :] - d["y"], axis=-1).min(-1)
        for k, v in x.items()
    }
    pairs = [("human", k) for k in x if k != "human"]
    return {
        "thumb": report(d["video"], thumb, pairs),
        "either": report(d["video"], either, pairs),
    }


def main():
    d = inputs()
    return future(d)


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    else:
        r = main()
        save("transfer.json", r)
        print("image-only transfer", r["thumb"]["delta"]["human minus grid"])
