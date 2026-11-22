"""Learn a distraction-probability map from early marks on unused MIT photos."""

from pathlib import Path
import numpy as np, json
from sklearn.ensemble import HistGradientBoostingRegressor


def load(name):
    with np.load(Path("vision") / (name + ".npz")) as arr:
        b = arr["base"].reshape(576, -1).astype(np.float32)
        z = arr["hidden"].reshape(576, -1).astype(np.float32)
    return b, z


def main():
    f = np.load("external.npz")
    x = []
    base = []
    ys = []
    rng = np.random.default_rng(266)
    for name, y in zip(f["ids"], f["targets"]):
        b, z = load(str(name))
        ix = rng.choice(576, 160, replace=False)
        x.append(z[ix])
        base.append(b[ix])
        ys.append(y.ravel()[ix])
    x = np.vstack(x)
    y = np.concatenate(ys)
    mean = x.mean(0)
    x -= mean
    gram = x.T @ x
    beta = np.linalg.solve(gram + np.eye(len(mean)), x.T @ (y - y.mean())).astype(
        "float32"
    )
    w, V = np.linalg.eigh(gram)
    pr = V[:, -24:]

    def transform(b, centered):
        return np.column_stack([b, centered @ beta + y.mean(), centered @ pr])

    inp = transform(np.vstack(base), x)
    m = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
    )
    m.fit(inp, y)
    results = []
    mapping = json.load(open("map.json"))
    assert not (set(mapping.values()) & set(f["ids"]))
    for uid, stem in mapping.items():
        b, z = load(stem)
        v = transform(b, z - mean)
        pred = m.predict(v).clip(0, 1)
        results.append(np.column_stack([pred, v]).reshape(24, 24, -1))
    np.savez_compressed(
        "dense.npz", ids=list(mapping), features=np.stack(results).astype("float16")
    )
    print(len(f["ids"]), len(results), results[0].shape)


if __name__ == "__main__":
    main()
