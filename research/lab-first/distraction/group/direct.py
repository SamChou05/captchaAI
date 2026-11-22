"""Direct suggestion after seeing the selected point, with the same first-region exclusion."""

import numpy as np

from inputs import index
from stats import Sample
from teachers import read, read_qwen


def test(d):
    model = read("test")
    other = read("train")
    model["awkward"] = read_qwen()
    other["awkward"] = model["awkward"]
    train = {d.m["id"][i]: i for i in d.training}
    all = {}
    for restriction, area in [("sam", d.valid), ("paint", d.priv)]:
        items = {}
        for h, i in enumerate(d.reading):
            t = d.target[i]
            valid = area[i]

            def trial(pos):
                if not np.isfinite(pos).all():
                    return None
                x, y = index(pos)
                if not valid[y, x]:
                    return None
                return np.array([t.secondary[y, x], t.strict[y, x]], float)

            auto = d.opt["points"][d.photo(i)]
            conf = {}
            candidates = {"codex_prior": auto[[6, 7]], "qwen_prior": auto[:2]}
            photo = d.m["id"][i]
            for name in model:
                fallback = auto[[6, 7]] if name == "codex" else auto[:2]
                point, c = model[name][i]
                candidates[name + "_only"] = [point]
                candidates[name] = [point, *fallback]
                conf[name] = c
                if photo in train:
                    point2, c2 = other[name][train[photo]]
                    candidates[name + "_other"] = [point2, *fallback]
            for k, pts in candidates.items():
                if k not in items:
                    items[k] = np.full((len(d.reading), 2), np.nan)
                hit = np.zeros(2)
                for pt in pts:
                    v = trial(pt)
                    if v is not None:
                        hit = v
                        break
                items[k][h] = hit
            for key, c in conf.items():
                if key + "_confident" not in items:
                    items[key + "_confident"] = np.full((len(d.reading), 2), np.nan)
                if c == 2:
                    items[key + "_confident"][h] = items[key][h]
        all[restriction] = items
    return all


def summary(d, score):
    sample = Sample(d, d.reading)
    pairs = [(k, v) for k in ["codex", "qwen"] for v in [k + "_prior", k + "_other"]]
    return {key: sample.summary(values, pairs) for key, values in score.items()}
