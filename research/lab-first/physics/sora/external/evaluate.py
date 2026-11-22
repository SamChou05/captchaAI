"""Test physics ratings against external opinions about the same Sora clip."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

# Reuse the parent experiment's pair-preserving, within-fold selection bootstrap.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import boot_mean, draw_boot

SETTINGS = [
    ("scalar", 1),
    ("scalar", 10),
    ("kernel", 0.1),
    ("kernel", 1),
    ("kernel", 10),
]
DRAWS = 256


def cohort(endpoint, source, outcomes):
    selected = [
        i for i, id_ in enumerate(source["ids"]) if outcomes[id_][endpoint] is not None
    ]
    ids = source["ids"][selected]
    rows = [outcomes[i] for i in ids]
    assert np.array_equal(source["counts"][selected], [r["physics"] for r in rows])
    categories = np.array([r["category"] for r in rows])
    kernel = source["dino"][np.ix_(selected, selected)].astype(float)
    probe = source["pe"][np.ix_(selected, selected)].astype(float)
    same = (categories[:, None] == categories[None, :]).astype(float)
    d = {
        "ids": ids,
        "groups": source["groups"][selected],
        "folds": source["folds"][selected],
        "category": categories,
        "features": source["ratings"][selected],
        "kernels": [kernel, probe, same],
    }
    return rows, d


def summarize_votes(rows, name):
    histogram = np.array([r[name] for r in rows])
    values = np.arange(1, 6) if name != "time" else np.array([0, 1, 0])
    n = histogram.sum(axis=1)
    mean = histogram @ values / n
    variance = histogram @ (values**2) / n - mean**2
    assert n.min() >= 5
    return mean, np.maximum(variance, 0), n


def sample(rows, task, k, seed):
    rng = np.random.default_rng(seed)
    values = np.arange(1, 6) if task != "time" else np.array([0, 1, 0])
    samples = np.empty((DRAWS, len(rows), k))
    for i, row in enumerate(rows):
        panel = np.repeat(values, row[task])
        ix = np.argsort(rng.random((DRAWS, len(panel))), axis=1)[:, :k]
        samples[:, i] = panel[ix]
    return samples


def fits(d, train, test, y):
    """Train each ridge setting on both outcome means. Center on training data."""
    raw = d["features"]
    z = (raw - raw[train].mean(0)) / np.maximum(raw[train].std(0), 1e-8)
    base = z @ z.T / z.shape[1]
    rich = base.copy()
    for k in d["kernels"]:
        mu = k[:, train].mean(1)
        centered = k - mu[:, None] - mu[None, :] + mu[train].mean()
        rich += centered / max(np.diag(centered)[train].mean(), 1e-8)
    avg = y[train].mean(0)
    eye = np.eye(len(train))
    pred = []
    for kind, alpha in SETTINGS:
        matrix = base if kind == "scalar" else rich
        coefficient = np.linalg.solve(
            matrix[np.ix_(train, train)] + alpha * eye, y[train] - avg
        )
        pred.append(matrix[np.ix_(test, train)] @ coefficient + avg)
    return np.stack(pred)


def prediction(d, observed, truth, same_domain):
    pm, pv, pn = observed
    ym, yv, yn = truth
    values = np.column_stack([pm, ym])
    n = len(pm)
    preds = np.zeros_like(values)
    names = ["physics_1", "physics_4", "physics_panel", "direct_1"]
    slopes = {name: np.zeros(n) for name in names}
    choices = []
    outer = d["folds"] if same_domain else d["category"]
    for f in np.unique(outer):
        test = np.flatnonzero(outer == f)
        train = np.flatnonzero(~np.isin(d["groups"], d["groups"][test]))
        cv = np.zeros((len(SETTINGS), n, 2))
        for g in np.unique(d["folds"][train]):
            held = train[d["folds"][train] == g]
            learn = train[d["folds"][train] != g]
            cv[:, held] = fits(d, learn, held, values)
        loss = np.mean((values[train] - cv[:, train]) ** 2, axis=1)
        best = np.argmin(loss, axis=0)
        choices.append([SETTINGS[i] for i in best])
        future = fits(d, train, test, values)
        for col in range(2):
            preds[test, col] = future[best[col], :, col]
        residual_p = pm[train] - cv[best[0], train, 0]
        residual_y = ym[train] - cv[best[1], train, 1]
        cov = np.mean(residual_p * residual_y)
        for label, k in [
            ("physics_1", 1),
            ("physics_4", 4),
            ("physics_panel", pn[train]),
        ]:
            noise = pv[train] * (pn[train] - k) / (k * (pn[train] - 1))
            slopes[label][test] = cov / np.mean(residual_p**2 + noise)
        # A single direct hint and the remaining target are disjoint votes.
        direct_cov = residual_y**2 - yv[train] / (yn[train] - 1)
        slopes["direct_1"][test] = direct_cov.mean() / np.mean(
            residual_y**2 + yv[train]
        )
    return preds, slopes, choices


def expected_loss(y0, p0, beta, source, truth):
    pm, pv, pn = source
    ym, yv, yn = truth
    variance = yv / (yn - 1) ** 2
    loss = {"automatic": (y0 - ym) ** 2 + variance}
    for name, k in [("physics_1", 1), ("physics_4", 4), ("physics_panel", pn)]:
        avg = y0 + beta[name] * (pm - p0)
        sample_variance = pv * (pn - k) / (k * (pn - 1))
        loss[name] = (avg - ym) ** 2 + beta[name] ** 2 * sample_variance + variance
    direct = beta["direct_1"]
    loss["direct_1"] = ((1 - direct) * (y0 - ym)) ** 2 + (
        direct + 1 / (yn - 1)
    ) ** 2 * yv
    return loss


def metrics(d, preds, target, boots, losses, panel):
    w = draw_boot(d, boots)
    point = np.ones((1, len(d["ids"])), int)
    base_loss = losses["automatic"]
    base = boot_mean(d, preds["automatic"], panel, w) if boots else None
    value = boot_mean(d, preds["automatic"], panel, point)[0]
    report = {}
    for k, guess in preds.items():
        reference = target if k in ("direct_1", "endpoint_ceiling") else panel
        score = boot_mean(d, guess, reference, point)[0]
        item = {
            "retained_mean": float(score),
            "gain": float(score - value),
        }
        if k in losses:
            item["mse"] = float(losses[k].mean())
        if boots and k not in (
            "automatic",
            "random",
            "endpoint_ceiling",
            "physics_direct",
        ):
            retained = boot_mean(d, guess, reference, w) - base
            mse_drop = base_loss - losses[k]
            item["gain_ci"] = np.percentile(retained, [2.5, 97.5]).tolist()
            item["mse_drop"] = float(mse_drop.mean())
            item["mse_drop_ci"] = np.percentile(
                (w @ mse_drop) / w.sum(1), [2.5, 97.5]
            ).tolist()
        report[k] = item
    return report


def experiment(rows, d, endpoint, boots):
    observed = summarize_votes(rows, "physics")
    truth = summarize_votes(rows, endpoint)
    pm, _, _ = observed
    ym, _, yn = truth
    physical = sample(rows, "physics", 4, 813)
    hint = sample(rows, endpoint, 1, 171)[:, :, 0]
    target = (ym * yn - hint) / (yn - 1)
    report = {
        "clips": len(rows),
        "prompts": len(set(d["groups"])),
        "votes": int(yn.sum()),
        "mean_vs_physics_rho": float(spearmanr(ym, pm).statistic),
    }
    for split in ["prompt", "category"]:
        y, beta, choices = prediction(d, observed, truth, split == "prompt")
        p0, y0 = y.T
        preds = {
            "automatic": y0[None, :],
            "random": np.zeros((1, len(y0))),
            "endpoint_ceiling": target,
            "physics_direct": pm[None, :],
            "physics_1": y0 + beta["physics_1"] * (physical[:, :, 0] - p0),
            "physics_4": y0 + beta["physics_4"] * (physical.mean(2) - p0),
            "physics_panel": (y0 + beta["physics_panel"] * (pm - p0))[None, :],
            "direct_1": y0 + beta["direct_1"] * (hint - y0),
        }
        losses = expected_loss(y0, p0, beta, observed, truth)
        result = metrics(
            d, preds, target, boots if split == "prompt" else 0, losses, ym[None, :]
        )
        report[split] = {
            "scores": result,
            "settings": choices,
            "mean_slopes": {k: float(v.mean()) for k, v in beta.items()},
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("../dataset.npz"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    with np.load(args.input) as d:
        source = dict(d)
    outcomes = {
        r["id"]: r
        for r in map(json.loads, Path("outcomes.jsonl").read_text().splitlines())
    }
    assert len(outcomes) == 180 and set(outcomes) == set(source["ids"])
    report = {
        "controls": source["rating_names"].tolist(),
        "ppe_frames": int(source["ppe_frames"]),
        "bootstrap": args.bootstrap,
        "draws": DRAWS,
    }
    for task in ["style", "alignment", "time"]:
        rows, d = cohort(task, source, outcomes)
        report[task] = experiment(rows, d, task, args.bootstrap)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
