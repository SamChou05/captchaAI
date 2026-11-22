"""Numerical summaries and paired uncertainty for new respondents selecting a photo edit."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


class Sample:
    def __init__(self, d, idx):
        self.photo = d.m["id"][idx]
        self.worker = d.m["worker"][idx]
        self.residual = np.array(
            [[d.target[i].secondary.any(), d.target[i].strict.any()] for i in idx]
        )

    def band(self, v, clusters="photo"):
        ids = self.photo if clusters == "photo" else self.worker
        _, ix = np.unique(ids, return_inverse=True)
        finite = np.isfinite(v)
        vals = np.bincount(ix, weights=np.nan_to_num(v))
        mass = np.bincount(ix, weights=finite.astype(float))
        if mass.sum() == 0:
            return None
        rng = bootstrap(len(vals))
        q = rng @ mass
        good = q > 0
        lo, hi = np.quantile((rng @ vals)[good] / q[good], [0.025, 0.975])
        return [round(float(x) * 100, 4) for x in (vals.sum() / mass.sum(), lo, hi)]

    def joint(self, v):
        _, p = np.unique(self.photo, return_inverse=True)
        _, u = np.unique(self.worker, return_inverse=True)
        weights = multiply(tuple(p), tuple(u))
        ok = np.isfinite(v)
        if not ok.any():
            return None
        z = (weights @ np.nan_to_num(v)) / (weights @ ok.astype(float))
        return [
            round(float(x) * 100, 4)
            for x in (np.nanmean(v), *np.quantile(z, [0.025, 0.975]))
        ]

    def count(self):
        return {
            "nonempty": len(self.photo),
            "eligible": self.residual[:, 0].sum().item(),
            "strict": self.residual[:, 1].sum().item(),
            "photos": len(set(self.photo)),
            "workers": len(set(self.worker)),
        }

    def summary(self, scores, pairs, full=True):
        out = {"meta": self.count()}
        for j, name in enumerate(["base", "strict"]):
            select = self.residual[:, j]
            scaled = {}
            effects = {}
            for k, v in scores.items():
                ok = np.isfinite(v[:, j])
                cond = ok & select
                if np.any(cond):
                    scaled[k] = [
                        round(float(np.mean(v[ok, j])) * 100, 4),
                        round(float(np.mean(v[cond, j])) * 100, 4),
                    ]
            for a, b in pairs:
                delta = scores[a][:, j] - scores[b][:, j]
                effects[a + "−" + b] = {
                    "all": self.band(delta),
                    "eligible": self.band(np.where(select, delta, np.nan)),
                }
                if full and j == 0:
                    effects[a + "−" + b]["photo_worker"] = self.joint(delta)
            out[name] = dict(rates=scaled, effects=effects)
        return out


@lru_cache(maxsize=8)
def bootstrap(count):
    return (
        np.random.default_rng(16518)
        .multinomial(count, np.full(count, 1.0 / count), 5000)
        .astype(float)
    )


@lru_cache(maxsize=2)
def multiply(pi, wi):
    rng = np.random.default_rng(16519)
    # Independent positive multipliers per photo and per person; cannot collapse singleton clusters.
    p = rng.exponential(size=(2000, max(pi) + 1))[:, pi]
    w = rng.exponential(size=(2000, max(wi) + 1))[:, wi]
    return p * w


def metadata(d):
    panel = Sample(d, d.eval)
    counts = panel.count()
    counts["reviews"] = len(d.eval) + d.empty_attempts
    counts["source_multiple"] = int(np.sum(d.m["components"][d.eval] > 1))
    target = panel.residual
    m = d.m
    counts["area_secondary_median_pct"] = (
        float(
            np.median(
                [
                    d.target[i].secondary.mean()
                    for i in d.eval
                    if d.target[i].secondary.any()
                ]
            )
        )
        * 100
    )
    counts["photo_coverage"] = len(set(panel.photo[target[:, 0]]))
    counts["time_original_paint_s"] = {
        name: float(np.median(m["seconds"][d.eval[mask]]))
        for name, mask in [
            ("all_nonempty", np.ones(len(d.eval), bool)),
            ("eligible", target[:, 0]),
        ]
    }
    training = Sample(d, d.training)
    counts["training"] = training.count()
    if d.stage == 3:
        cases = np.array(json.loads(Path("audit.json").read_text()))
        codes = "".join(Path("audit-codes.txt").read_text().split())
        assert len(cases) == len(codes) == 96 and set(codes) <= set("URDS")
        counts["audit"] = dict(Counter(codes))
        counts["audit_photos"] = len(set(m["id"][cases]))
        counts["audit_workers"] = len(set(m["worker"][cases]))
    return counts
