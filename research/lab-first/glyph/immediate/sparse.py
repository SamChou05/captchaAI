"""Sensitivity to strong low-dimensional fusion and matched batch release volume."""

from pathlib import Path

import numpy as np
from scipy.special import logit

from data import features, load, primary, reader
from extensions import ordered
from metrics import confusion
from model import logistic, nested, predict, trees
from run import binary, prob, save
from triage import branches, sample


def sparse(d, p, q):
    # Model probabilities can carry nonlinear information near their extremes.
    def odds(x):
        return logit(np.clip(x, 0.02, 0.98))

    pair = (p + q) * 0.5
    f = features(d)[0]
    top, second = f[:, 1], f[:, 2]
    modal = np.column_stack([top, second, odds(pair)])
    xs = dict(
        overall=modal,
        split=np.column_stack([top, second, odds(p), odds(q)]),
        simple=np.column_stack([top, second, pair]),
        only=np.column_stack([pair, second]),
    )

    def heads(tr, te):
        out = {}
        for name, x in xs.items():
            out[name] = predict(logistic(), x, d["state"], tr, te, 3)
        out["simpletrees"] = predict(trees(), modal, d["state"], tr, te, 3)
        r = predict(logistic(), modal[:, [0, 2]], d["top"], tr, te, 2)[:, 1]
        t = predict(logistic(), modal[:, [1]], d["other"], tr, te, 2)[:, 1]
        out["factor"] = np.column_stack([(1 - r) * (1 - t), r, (1 - r) * t])
        return out

    return nested(d["fold"], d["state"], heads)[0]


def main():
    d = load(True)
    ids = d["sample"][d["starts"]]
    p = d["blind"]
    q = reader(ids, Path("informed.csv"))
    met = sparse(d, p, q)
    raw = primary(d)
    rich = np.load("results/rich_predictions.npz")
    options = {
        **raw,
        **{"rich_" + n: rich[n] for n in rich.files},
        **{"sparse_" + n: v for n, v in met.items()},
    }
    panels = raw["ensemble"]
    base = panels[:, 0] < 0.5
    gt = d["defect"]
    details = {}
    for k, v in options.items():
        after = prob(v, d["top"])
        details[k] = dict(auto=binary(gt, 1 - v[:, 0]), review=binary(gt, after))
    # The same 32 release-only audit locations as before.
    i, _ = sample(d["fold"], np.where(base, 0, panels[:, 1]), 32)
    touched = i & d["top"]
    reviewed = base | touched
    counts = {}
    for n, v in options.items():
        approved = np.zeros(len(gt), bool)
        for f in range(4):
            ix = d["fold"] == f
            approved[ordered(v[:, 0], ix, np.sum(ix & ~reviewed))] = True
        counts[n] = dict(
            errors_in_releases=int(gt[approved].sum()),
            caught_among_four=int(np.sum(~approved & touched)),
        )
    # Audits at the same model-specific review volumes, without tuning the head to test outcomes.
    audit = {}
    for k, v in options.items():
        b = v[:, 0] < 0.5
        pick, _ = sample(d["fold"], np.where(b, 0, v[:, 1]), 32)
        final = b | (pick & d["top"])
        audit[k] = confusion(gt, final, b)
    use, _ = sample(d["fold"], branches(panels)[3], 32)
    diag = {}
    for n, ix in [("all", np.ones(len(gt), bool)), ("focus32", use), ("audit32", i)]:
        first = (p > 0.5) == d["top"]
        second = (q > 0.5) == d["top"]
        diag[n] = dict(
            both_right=int((ix & first & second).sum()),
            both_wrong=int((ix & ~first & ~second).sum()),
            discordant=int((ix & (first != second)).sum()),
        )
    indices = dict(
        priority32=ids[use].tolist(),
        audit32=ids[i].tolist(),
        catch=ids[touched].tolist(),
    )
    save(
        "results/controls.json",
        dict(
            methods=details,
            audit=audit,
            matched_volume=dict(
                released=int((~reviewed).sum()),
                reviewed_errors=int(np.sum(~reviewed & gt)),
                automated=counts,
            ),
            agreement=diag,
            items=indices,
        ),
    )


if __name__ == "__main__":
    main()
