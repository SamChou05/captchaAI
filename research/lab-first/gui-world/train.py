"""Cross-fit a usability/reward head on disjoint websites."""

import numpy as np

from dataset import load

DRAWS = 50


def plan(site):
    rng = np.random.default_rng(315693)
    sites = rng.permutation(np.unique(site))
    for j in range(5):
        test = np.isin(site, sites[j::5])
        train = np.setdiff1d(sites, site[test])
        assert not set(site[test]) & set(train)
        candidates = {s: np.flatnonzero(site == s) for s in train}
        for draw in range(DRAWS):
            unique = rng.permutation(train)[:32]
            ids = np.array([rng.choice(candidates[s]) for s in unique])
            k = rng.integers(2, size=len(ids))
            assert len(set(site[ids])) == 32
            yield draw, test, ids, k


def ridge(x, y, q, intercept):
    if intercept:
        center = x.mean(axis=0)
        base = y.mean(axis=0)
        x = x - center
        q = q - center
        y = y - base
    else:
        base = 0.0
    norm = np.sqrt(np.mean(x**2, axis=0)).clip(0.05)
    x = x / norm
    q = q / norm
    # Unit penalty on standardized coefficients in mean-squared-error units.
    cov = x.T @ x + len(x) * np.eye(x.shape[-1])
    return q @ np.linalg.solve(cov, x.T @ y) + base


def fit():
    u, h, site, feat, _ = load()
    bins = {
        "expert": u,
        "qwen_soft": feat["qwen"],
        "qwen_binary": feat["qwen"] > 0.5,
        "state": feat["state_change"],
        "dom": feat["dom_semantic"],
        "compound": feat["compound"],
    }

    def signed(x):
        return x[:, 1] - x[:, 0]

    pairs = {
        "majority": h,
        "qwen_pair": np.sign(signed(feat["qwen_pair_both"])),
        "compound": np.sign(signed(feat["compound"])),
        "dom": np.sign(signed(feat["dom_semantic"])),
    }
    y1 = np.stack(list(bins.values()), axis=-1)
    y2 = np.stack(list(pairs.values()), axis=-1)
    schedule = list(plan(site))
    output = {}
    for scope in ["screen", "operator", "tiny"]:
        cols = [
            name
            for name in feat
            if name not in ["qwen_pair_both", "qwen_pair", "compound", "qwen_source"]
        ]
        if scope == "screen":
            cols = [name for name in cols if not name.startswith(("dom_", "operator_"))]
        if scope == "tiny":
            cols = ["operator_mark", "dom_semantic"]
        x1 = np.stack([feat[name] for name in cols], axis=-1)
        x2 = np.column_stack([signed(x1), signed(feat["qwen_pair_both"])])
        for budget in [8, 32]:
            binary = np.full((DRAWS, len(u), 2, len(bins)), np.nan)
            compare = np.full((DRAWS, len(u), len(pairs)), np.nan)
            for draw, test, ind, side in schedule:
                ids = ind[:budget]
                ks = side[:budget]
                binary[draw, test] = ridge(x1[ids, ks], y1[ids, ks], x1[test], True)
                compare[draw, test] = ridge(x2[ids], y2[ids], x2[test], False)
            assert np.isfinite(binary).all() and np.isfinite(compare).all()
            for j, k in enumerate(bins):
                output[f"{scope}_{budget}_binary_{k}"] = binary[:, :, :, j]
            for j, k in enumerate(pairs):
                if scope == "tiny":
                    continue
                z = compare[:, :, j]
                output[f"{scope}_{budget}_pair_{k}"] = np.stack([-z, z], axis=-1)
    return output
