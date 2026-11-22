"""One manually transferred thumb point with full demonstration evidence."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from fetch import ROOT, events, manifest


def rows(path):
    out = [json.loads(l) for l in Path(path).read_text().splitlines()]
    data = {r["id"]: r for r in out}
    assert len(out) == len(data)
    return data


def points(a):
    ks = ["contact_thumb", "contact_index"]
    return np.array([[a[k]["x"], a[k]["y"]] for k in ks]), np.array(
        [not a[k]["occluded"] for k in ks]
    )


def inputs():
    tracks = rows(ROOT / "tracks.jsonl")
    vis = {k: rows(ROOT / (k + ".jsonl")) for k in ["qwen", "molmo"]}
    out = []
    for rec in events():
        k = rec["id"]
        m = manifest(k)
        init = m["anchors"][str(m["observation"])]
        end = m["anchors"][str(m["contact"])]
        if "contact_obj_bbox" not in init:
            continue
        dim = np.array([m["width"], m["height"]])
        diag = np.linalg.norm(dim)
        scale = dim / diag
        y, visible = points(init)
        final, _ = points(end)
        bbox = np.array(init["contact_obj_bbox"]["coords"]).reshape(4, 2) / diag
        center = bbox.mean(0)
        xy = {s: np.array(v) * scale for s, v in tracks[k]["points"].items()}
        xy["identity"] = final / diag
        xy["center"] = np.repeat(center[None], 2, axis=0)
        r = {
            "id": rec["id"],
            "verb": rec["verb"],
            "y": y / diag,
            "visible": visible,
            "box": bbox,
            "video": k.split("_")[0],
            **xy,
            **{s: np.array(v[k]["point"]) * scale for s, v in vis.items()},
        }
        out.append(r)
    data = {k: np.array([r[k] for r in out]) for k in out[0]}
    data["fold"] = np.array(
        [
            int(hashlib.sha256(("ego.374|" + a).encode()).hexdigest(), 16) % 5
            for a in data["video"]
        ]
    )
    assert len(out) == 123 and len(set(data["video"])) == 119
    return data


def fit(x, target):
    # Isotropic regression of a 2D displacement with a Huber objective.
    # Units here are percentage of image diagonal. Penalize large mix weights.
    z = x * 100.0
    y = target * 100.0

    def cost(w):
        err = z @ w - y
        r = np.linalg.norm(err, axis=1)
        loss = np.where(r < 2, 0.5 * r**2, 2 * r - 2)
        g = err * np.minimum(1, 2 / np.maximum(r, 0.001))[:, None]
        grad = np.sum(z * g[:, :, None], (0, 1)) / len(y)
        return loss.mean() + 0.05 * w @ w, grad + 0.10 * w

    opt = minimize(
        cost,
        np.zeros(z.shape[-1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    assert opt.success, opt.message
    return opt.x


TRACK = ["backward", "object", "scene", "sift", "sift_local", "identity", "center"]


def candidates(d, i):
    base = d["object"][:, i]
    terminal = d["identity"][:, i] - d["identity"][:, 1 - i]
    j = 1 - i
    choices = {k: d[k][:, i] for k in TRACK}
    for k in TRACK:
        if k not in ("identity", "center"):
            choices[k + "_translated"] = d[k][:, j] + terminal
    for k in ["qwen", "molmo"]:
        choices[k] = d[k] + terminal if i == 1 else d[k]
    x = np.stack([v - base for k, v in choices.items() if k != "object"], axis=-1)
    return base, choices, x


def pck(e):
    return np.stack([e, (e <= 0.01).astype(float), (e <= 0.05).astype(float)], axis=-1)


def report(groups, errors, contrasts):
    _, u = np.unique(groups, return_inverse=True)
    n = len(set(u))
    count = np.bincount(u)
    b = np.random.default_rng(3782).multinomial(n, np.repeat(1 / n, n), 5000)
    norms = b @ count
    v = {k: pck(err) for k, err in errors.items()}
    # If training draws present, average *scores* rather than predictions.
    v = {k: r.mean(0) if r.ndim == 3 else r for k, r in v.items()}
    names = ["distance", "pck01", "pck05"]
    result = {"n": len(groups), "videos": n, "scores": {}, "delta": {}}
    for k, a in v.items():
        result["scores"][k] = {s: float(a[:, j].mean()) for j, s in enumerate(names)}
        result["scores"][k]["hits"] = [float(x) for x in a[:, 1:].sum(0)]
    for k, c in contrasts:
        diff = v[k] - v[c]
        eff = {}
        for j, name in enumerate(names):
            sims = (b @ np.bincount(u, weights=diff[:, j])) / norms
            eff[name] = {
                "point": diff[:, j].mean(),
                "ci95": np.quantile(sims, [0.025, 0.975]).tolist(),
            }
        result["delta"][k + " minus " + c] = eff
    return result


def assist(d):
    base, raw, x = candidates(d, 1)
    target = d["y"][:, 1]
    extra = d["y"][:, 0] - d["object"][:, 0]
    permuted = np.empty_like(extra)
    for f in range(5):
        ids = np.flatnonzero(d["fold"] == f)
        ids = ids[np.argsort(d["video"][ids])]
        other = np.roll(ids, len(ids) // 2)
        assert np.all(d["video"][ids] != d["video"][other])
        permuted[ids] = extra[other]
    variants = {"auto": x}
    for name, resid in [
        ("human", extra),
        ("shuffled", permuted),
        ("substitute", d["backward"][:, 0] - d["object"][:, 0]),
    ]:
        variants[name] = np.concatenate([x, resid[:, :, None]], axis=-1)
    out = raw.copy()
    selected = np.empty_like(base)
    for f in range(5):
        test = d["fold"] == f

        def precise(pred, test=test):
            err = np.linalg.norm(pred[~test] - target[~test], axis=-1)
            return np.mean(err <= 0.01)

        best = max(raw.values(), key=precise)
        selected[test] = best[test]
    out["selected"] = selected
    coeff = {}
    for k, mat in variants.items():
        point = base.copy()
        weights = []
        for f in range(5):
            test = d["fold"] == f
            w = fit(mat[~test], (target - base)[~test])
            point[test] += mat[test] @ w
            weights.append(w.tolist())
        out[k] = point
        coeff[k] = weights
    out["click_alone"] = d["y"][:, 0]
    out["translated"] = d["y"][:, 0] + d["identity"][:, 1] - d["identity"][:, 0]
    out["corrected_grid"] = base + extra
    return out, coeff


def main():
    d = inputs()
    predicted, co = assist(d)
    truth = d["y"][:, 1]
    errors = {k: np.linalg.norm(p - truth, axis=-1) for k, p in predicted.items()}
    pair_diff = d["y"][:, 0] - truth - d["identity"][:, 0] + d["identity"][:, 1]
    same = np.linalg.norm(pair_diff, axis=1) < 1e-8
    result = {
        "identical_relative_offsets": int(same.sum()),
        "median_paired_error": np.median(np.linalg.norm(pair_diff, axis=1)),
        "human_weights": [r[-1] for r in co["human"]],
    }
    contrasts = [
        ("human", k)
        for k in (
            "auto",
            "object",
            "scene",
            "sift_local",
            "backward",
            "translated",
            "shuffled",
            "substitute",
            "selected",
        )
    ]
    contrasts.extend([("corrected_grid", "object"), ("translated", "object")])
    for name, mask in [
        ("all", np.ones(len(truth), bool)),
        ("thumb_visible", d["visible"][:, 0]),
        ("both_visible", d["visible"].all(1)),
        ("nontranslated", ~same),
    ]:
        result[name] = report(
            d["video"][mask], {k: v[mask] for k, v in errors.items()}, contrasts
        )
    return result


def save(name, r):
    path = ROOT / name
    if "--check" in sys.argv:
        old = json.loads(path.read_text())

        def check(a, b):
            if isinstance(b, dict):
                assert a.keys() == b.keys()
                for key in b:
                    check(a[key], b[key])
            else:
                np.testing.assert_allclose(a, b, atol=1e-7)

        check(r, old)
    else:
        path.write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    r = main()
    save("assistance.json", r)
    print("assistance", r["all"]["delta"]["human minus auto"])
