"""Select between cross-family images with the strongest blinded estimates available."""

import itertools
import sys
from collections import defaultdict

import numpy as np

from fit import forecast
from results import interval
from trial import ROLES, join, roles, save


def schedule(d):
    by = defaultdict(dict)
    for n, m in enumerate(d["model"]):
        group = by[d["prompt_id"][n]]
        if m not in group or d["id"][n] < d["id"][group[m]]:
            group[m] = n
    people = d["user"][:, ROLES]
    prior = (1 << people[:, :, :3]).sum(-1)
    held = (1 << people[:, :, 3:]).sum(-1)
    for key, g in by.items():
        for i, j in itertools.combinations(g.values(), 2):
            if d["family"][i] == d["family"][j]:
                continue
            va = (held[i, :, None] & prior[j, None, :]) == 0
            vb = (prior[i, :, None] & held[j, None, :]) == 0
            u, v = np.where(va & vb)
            assert len(u)
            yield key, i, j, u, v


def run(d, mode):
    r = roles(d)
    p = forecast(d, mode, "codex", False, True)
    new = forecast(d, mode, "codex", True, True)
    gated = np.where(r["pass"], new, p)
    prompts = []
    old = []
    checked = []
    single = []
    total = 0
    for k, i, j, a, b in schedule(d):
        total += len(a)
        first = p[i, a] >= p[j, b]
        prompts.append(k)
        for prom, results in [(p, old), (gated, checked), (new, single)]:
            pa = np.where(first, prom[i, a], p[i, a])
            pb = np.where(first, p[j, b], prom[j, b])
            results.append(
                np.where(pa >= pb, r["target"][i, a], r["target"][j, b]).mean()
            )
    ids = np.asarray(prompts)
    return {
        "contests": len(ids),
        "joint_role_assignments": total,
        "baseline": np.mean(old),
        "gated": np.mean(checked),
        "single": np.mean(single),
        "gain_gated": interval(ids, np.array(checked) - old),
        "gain_single": interval(ids, np.array(single) - old),
    }


if __name__ == "__main__":
    d = join("codex")
    out = {s: run(d, s) for s in ("new", "existing")}
    save("finalists.json", out, "--check" in sys.argv)
    print(out)
