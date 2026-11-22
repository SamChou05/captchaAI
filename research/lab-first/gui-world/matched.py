"""Compare supervisory sources on the 68 pairs independently scored by Codex."""

import json
from pathlib import Path

import numpy as np

from dataset import load
from report import ci, hits
from train import DRAWS, plan, ridge


def experiment():
    u, h, site, features, readers = load()
    one = u.sum(axis=1) == 1
    first, forced = (a[one] for a in readers["combined"])
    truth = (u[:, 1] - u[:, 0])[one]
    humans = h[one]
    site = site[one]
    assert len(site) == 68 and len(set(site)) == 57 and np.isfinite(forced).all()
    dom = np.sign(features["dom_semantic"][one, 1] - features["dom_semantic"][one, 0])
    comparators = {
        "people": humans,
        "expert": truth,
        "codex": first,
        "codex_forced": forced,
        "dom": dom,
    }
    targets = np.stack(list(comparators.values()), axis=-1)
    direct = {k: v for k, v in comparators.items() if k != "expert"}
    direct.update(
        {
            "prior": np.ones(68),
            "people_prior": np.where(humans == 0, 1, humans),
            "codex_prior": np.where(first == 0, 1, first),
            "dom_prior": np.where(dom == 0, 1, dom),
            "dom_then_codex": np.where(dom == 0, forced, dom),
            "codex_then_dom": np.where(first == 0, np.where(dom == 0, 1, dom), first),
        }
    )
    diff = {
        k: (x[one, 1] - x[one, 0])
        for k, x in features.items()
        if k not in ["compound", "qwen_pair", "qwen_source"]
    }
    screen = [v for k, v in diff.items() if not k.startswith(("operator_", "dom_"))]
    models = {
        "screen": np.array(screen).T,
        "lab": np.array(list(diff.values())).T,
        "compact": np.stack([forced, dom, np.ones(68)], axis=1),
    }
    choices = {k: v for k, v in direct.items()}
    gain = {}
    for space, x in models.items():
        vals = np.full((DRAWS, len(truth), len(comparators)), np.nan)
        for draw, test, ids, _ in plan(site):
            vals[draw, test] = ridge(x[ids], targets[ids], x[test], False)
        assert np.isfinite(vals).all()
        for j, k in enumerate(comparators):
            choices[space + "_" + k] = np.sign(vals[:, :, j]).mean(axis=0)
        human_score = hits(choices[space + "_people"], truth)
        for k in ["codex", "codex_forced", "dom"]:
            delta = human_score - hits(choices[space + "_" + k], truth)
            gain[space + "_people_minus_" + k] = ci(delta * 100, site)
    hard = forced != truth
    results = {}
    for k, s in choices.items():
        win = hits(s, truth)
        results[k] = {
            "correct": round(float(win.sum()), 2),
            "of": 68,
            "on_codex_errors": round(float(win[hard].sum()), 2),
            "balanced": round((win[truth > 0].mean() + win[truth < 0].mean()) / 2, 4),
        }
    for a, b in [
        ("people_prior", "codex_prior"),
        ("people_prior", "codex_then_dom"),
        ("people", "codex"),
    ]:
        gain[a + "_minus_" + b] = ci(
            100 * (hits(choices[a], truth) - hits(choices[b], truth)), site
        )
    return {"scores": results, "people_minus_auto_pp": gain}


if __name__ == "__main__":
    Path("matched.json").write_text(json.dumps(experiment(), indent=2) + "\n")
