"""Paired uncertainty for take selection, varying both scripts and evaluation raters."""

import json
from collections import defaultdict

import numpy as np

from analyze import SEED, predictions
from inputs import load, panel

r = load()
gs = r["groups"]
gs = gs[r["seconds"][gs].max(1) < 3]
script = r["sentence"][gs[:, 0]]
names, inv = np.unique(script, return_inverse=True)
ratings = r["ratings"]
intended = r["intended"]
idx = np.arange(len(intended))
matched = ratings == intended[:, None]
valid = ratings >= 0
clip = next(
    i
    for i, k in enumerate(r["clip"])
    if k == "Parler-TTS-mini-v1/sample3/Template2/Emphasis/neighbor/soon.wav"
)
example, exindex = np.where(gs == clip)
assert len(example) == 1
rep = 2000
rng = np.random.default_rng(712)
rw = np.vstack(
    [np.ones((1, ratings.shape[1])), rng.exponential(size=(rep, ratings.shape[1]))]
)
sw = np.vstack([np.ones((1, len(names))), rng.exponential(size=(rep, len(names)))])[
    :, inv
]
sw /= sw.sum(1, keepdims=True)


def z(v):
    a = v[idx, intended][gs]
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-10)


w = z(r["whi"])
e = z(r["empha"][:, :, 0])
u = z(r["nwu"])
fixed = {
    "z2": (w + e) / 2,
    "z3": (w + e + u) / 3,
    "z6": (
        w
        + e
        + u
        + z(r["empha"][:, :, 3])
        + z(r["empha"][:, :, 4])
        + z(r["pitch"][:, :, 0])
    )
    / 6,
}
res = defaultdict(list)
byscript = defaultdict(list)
soon = defaultdict(list)
for draw in range(30):
    donor = panel(r, np.random.default_rng(SEED + 10000 + draw))
    pred = predictions(r, ratings[:, donor], draw, False, False, True)
    vw = rw * (~donor)
    # Weights on held-out raters only. All prediction functions stay fixed.
    hit = (vw @ matched.T) / (vw @ valid.T)
    values = (hit[:, gs] * sw[:, :, None]).reshape(len(rw), -1)
    labels = [
        "human256",
        "human64",
        "human320",
        "human64_plus_auto256",
        "shuffled256",
        "tempered_labels256",
        "specialist_labels256",
    ]
    scoring = {k: pred[k][idx, intended][gs] for k in labels}
    scoring.update(fixed)
    selected = []
    for k, s in scoring.items():
        pick = s == s.max(1, keepdims=True)
        pick = pick / pick.sum(1, keepdims=True)
        selected.append(pick.ravel())
        soon[k].append(pick[example[0]])
        byscript[k].append(
            [np.mean((pick * hit[0, gs]).sum(1)[script == name]) for name in names]
        )
    for k, x in zip(scoring, (values @ np.array(selected).T).T):
        res[k].append(x)
means = {k: np.mean(v, 0) for k, v in res.items()}


def summarize(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


out = {k: summarize(means["human256"] - v) for k, v in means.items() if k != "human256"}
print(
    json.dumps(
        {
            "delta_vs_human256": out,
            "soon_sample_probabilities": {
                k: np.mean(v, 0).tolist() for k, v in soon.items()
            },
            "by_script": {
                k: dict(zip(names, np.mean(v, 0))) for k, v in byscript.items()
            },
        },
        indent=2,
    )
)
