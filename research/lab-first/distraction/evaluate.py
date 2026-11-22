"""Independent viewer agreement on the proposed single removal location."""

from pathlib import Path
import numpy as np, json
from scipy.ndimage import maximum_filter
from rank import points

BOOT = 2000


def make():
    d = dict(np.load("marks.npz"))
    opts = dict(np.load("options.npz"))
    trial = np.flatnonzero(d["panel"] == 2)
    ids = list(opts["ids"])
    photo = np.array([ids.index(uid) for uid in d["id"][trial]])
    acts = {}
    for k, v in zip(opts["names"], points(opts["points"]).T):
        acts[str(k)] = v[photo]
    for suffix in ["", "_standing"]:
        prior = np.load(f"automatic_late{suffix}.npz")
        acts["early"] = prior["initial"][photo]
        acts["base" + suffix] = prior["points"][photo]
        other = np.load(f"decision{suffix}.npz")
        assert np.array_equal(trial, other["review_indices"])
        for k in ("raw", "fixed", "added"):
            acts[k + suffix] = other[k]
    imgkey = Path("coarse/automatic.npz")
    if imgkey.exists():
        v = np.load(imgkey)
        assert np.array_equal(v["ids"], opts["ids"])
        acts["early_key_predictor"] = v["points"][photo, -1]
    return d, trial, ids, acts


def bootstrap(d, ids, nboot=BOOT):
    rng = np.random.default_rng(5904)
    people = d["worker"].max() + 1
    w = np.vstack([np.ones(people), rng.exponential(size=(nboot, people))])
    n = len(ids)
    pix = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=nboot)])
    return w, pix


def overlap(d, trial, ids, arr, wide=0):
    mask = d["mask"]
    if wide:
        mask = maximum_filter(mask, size=(1, wide * 2 + 1, wide * 2 + 1))
    mask = mask.reshape(len(mask), 96 * 96)
    out = {}
    for uid in ids:
        pix = uid == d["id"]
        test = np.flatnonzero(pix & (d["panel"] == 3))
        obs = np.flatnonzero(pix[trial])
        x = mask[test][:, arr[obs]]
        out[uid] = (test, obs, x.astype(float))
    return out


def interval(a):
    return [float(a[0]), *map(float, np.nanquantile(a[1:], [0.025, 0.975]))]


def summarize(d, trial, ids, measures, methods, query="all", target="all", boot=BOOT):
    w, pix = bootstrap(d, ids, boot)
    worker = d["worker"]
    total = np.zeros((boot + 1, len(methods)))
    denom = np.zeros(boot + 1)
    ne = 0
    nr = 0
    keep = np.ones(len(worker), bool)
    outcome = np.ones(len(worker), bool)
    if query == "marked":
        keep = d["components"] > 0
    if query == "single":
        keep = d["components"] == 1
    if query == "many":
        keep = d["components"] > 1
    if query == "fast":
        keep = (d["components"] > 0) & (d["seconds"] <= 10)
    if target == "marked":
        outcome = d["components"] > 0
    if target == "engaged":
        outcome = ~d["empty_assignment"]
    for j, uid in enumerate(ids):
        test, obs, v = measures[uid]
        q = keep[trial[obs]]
        g = outcome[test]
        if not q.any() or not g.any():
            continue
        nr += q.sum()
        ne += g.sum()
        weights = w[:, worker[test[g]]]
        weights /= weights.sum(1)[:, None]
        src = w[:, worker[trial[obs[q]]]]
        src /= src.sum(1)[:, None]
        cart = weights[:, :, None] * src[:, None, :]
        names = len(methods)
        n = (cart.reshape(boot + 1, -1) * pix[:, j, None]) @ v[g][:, q].reshape(
            -1, names
        )
        total += n
        denom += pix[:, j]
    scores = total / np.where(denom[:, None] > 0, denom[:, None], np.nan)
    outputs = dict(zip(methods, scores.T))
    comp = {}
    for ref in ["fixed", "added", "fixed_standing", "added_standing"]:
        vals = outputs[ref]
        comp[ref] = {
            k: interval(vals - v)
            for k, v in outputs.items()
            if k
            in [
                "codex1",
                "base",
                "base_standing",
                "early",
                "early_key_predictor",
                "fixed",
                "fixed_standing",
            ]
        }
    return dict(
        photos=int(denom[0]),
        reviews=int(nr),
        evals=int(ne),
        rates={k: float(v[0]) for k, v in outputs.items()},
        diff=comp,
    )


def run():
    d, trial, ids, acts = make()
    arr = np.column_stack(list(acts.values()))
    methods = list(acts)
    out = {}
    for wide in [0, 2]:
        vals = overlap(d, trial, ids, arr, wide)
        tasks = [("all", "all")]
        if wide == 0:
            tasks += [(k, "all") for k in ["marked", "single", "many", "fast"]] + [
                ("marked", "marked")
            ]
        for source, ev in tasks:
            out[f"wide{wide}_{source}_{ev}"] = summarize(
                d, trial, ids, vals, methods, source, ev
            )
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
