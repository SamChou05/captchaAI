"""Rank all videos with unequal PC for an identical prompt, bootstrapping prompts."""

import json
from pathlib import Path

import numpy as np
from models import column, fit, pair_logistic
from source import audit, load, pairs


def metrics(rows, pred, logits=None):
    a, b = pairs(rows)
    gap = column(rows, "pc")[a] - column(rows, "pc")[b]
    direction = np.sign(gap)
    margins = {}
    for name, v in pred.items():
        parts = name.split("_")
        if len(parts) == 1:
            margins[name] = (v[a] - v[b]) * direction[:, None]
            continue
        base = pred[parts[0]]
        A = v[a] - base[b]
        B = base[a] - v[b]
        margins[name + "_either"] = np.concatenate([A, B], axis=1) * direction[:, None]
        margins[name + "_both"] = (v[a, :, None] - v[b, None, :]).reshape(
            len(a), -1
        ) * direction[:, None]
    if logits:
        margins.update(logits)
    win = {k: (v > 1e-9).mean(1) for k, v in margins.items()}
    tie = {k: (abs(v) <= 1e-9).mean(1) for k, v in margins.items()}
    gen = column(rows, "generator")
    known = np.isin(gen, ["cogvideo", "hunyuan", "cosmos"])
    group = column(rows, "group")[a]
    out = {}
    for key, sel in [
        ("all", np.ones(len(a), bool)),
        ("gap2", abs(gap) >= 2),
        ("gap3", abs(gap) >= 3),
        ("auto_tie", tie["raw"] > 0),
        ("auto_strict", tie["raw"] == 0),
        ("new_prompts", ~column(rows, "panel")[a]),
        ("two_unseen_generators", ~known[a] & ~known[b]),
    ]:
        vals = {}
        hits = {}
        blocks, ids, sizes = np.unique(
            group[sel], return_inverse=True, return_counts=True
        )
        n = len(blocks)
        if n == 0:
            continue
        weights = np.random.default_rng(382).multinomial(n, np.ones(n) / n, size=5000)
        norm = weights @ sizes
        for tag in win:
            hit = win[tag][sel] + 0.5 * tie[tag][sel]
            hits[tag] = np.bincount(ids, weights=hit)
            vals[tag] = dict(
                accuracy=hit.mean(),
                equal_prompt=np.mean(hits[tag] / sizes),
                pc_regret=np.mean(abs(gap[sel]) * (1 - hit)),
                strict=win[tag][sel].mean(),
                tied=tie[tag][sel].mean(),
            )
        contrasts = [("cal", "raw"), ("text", "cal")]
        for base in ("cal", "text", "rank"):
            if base not in hits:
                continue
            for arm in [k for k in hits if k.startswith(base + "_")]:
                contrasts.append((arm, base))
            contrasts.append((base + "_all_both", base + "_one_both"))
            if base + "_two_either" in hits:
                contrasts.append((base + "_one_both", base + "_two_either"))
        change = np.stack([hits[x] - hits[y] for x, y in contrasts], axis=1)
        ci = np.quantile(weights @ change / norm[:, None], [0.025, 0.975], axis=0).T
        stats = {
            x + " vs " + y: [float(diff.sum() / sel.sum()), *bounds.tolist()]
            for (x, y), diff, bounds in zip(contrasts, change.T, ci)
        }
        out[key] = dict(
            pairs=int(sel.sum()),
            prompts=n,
            clips=len(set(a[sel]) | set(b[sel])),
            methods=vals,
            gains=stats,
        )
    return out


def write(name, obj):
    Path(name).write_text(json.dumps(obj, indent=2) + "\n")


def main():
    data = load()
    write("audit.json", audit(data))
    result = {}
    for label in ("strict", "full", "valid"):
        rows = [r for r in data[1] if r[label]]
        pred = fit(rows)
        logits = pair_logistic(rows) if label == "strict" else None
        scores = metrics(rows, pred, logits)
        result[label] = (
            scores if label == "strict" else {k: scores[k] for k in ("all", "gap2")}
        )
        if label == "strict":
            np.savez_compressed(
                "predictions.npz",
                id=column(rows, "id"),
                group=column(rows, "group"),
                fold=column(rows, "fold"),
                pc=column(rows, "pc"),
                **pred,
            )
        print(
            label,
            scores["all"]["pairs"],
            {n: round(v["accuracy"], 4) for n, v in scores["all"]["methods"].items()},
            flush=True,
        )
        write("ranking.json", result)


if __name__ == "__main__":
    main()
