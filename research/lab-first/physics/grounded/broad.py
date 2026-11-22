"""Replicate a preference inferred from one worker's ratings using another worker."""

import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import bands_for, interval


def load():
    with gzip.open("broad.json.gz", "rt") as f:
        data = json.load(f)
    items = defaultdict(dict)
    for row in data:
        items[row["prompt_id"]][row["model"]] = {
            k: np.r_[v, np.mean(v)] for k, v in row["votes"].items()
        }
    return items


def rates(groups):
    prompts = []
    gains = []
    n = 0
    dpo = 0
    probes = 0
    names = ["model_prior", "PTV", "persistence", "SA", "full"]
    for key, models in groups.items():
        banned = set().union(*(set(m) for m in models.values()))
        # Prior for the model identities, excluding every test person and the test scene.
        values = defaultdict(list)
        for other, entries in groups.items():
            if other == key:
                continue
            for g, people in entries.items():
                v = [s[-1] for k, s in people.items() if k not in banned]
                if v:
                    values[g].append(np.mean(v))
        means = {k: np.mean(v) for k, v in values.items()}
        row = []
        for a, b in itertools.combinations(models, 2):
            v, w = models[a], models[b]
            ys = (
                np.mean(list(v.values()), axis=0) - np.mean(list(w.values()), axis=0)
            )[-1]
            if min(len(v), len(w)) >= 2 and abs(ys) * 3 >= 1 - 1e-9:
                dpo += 1
            ids = sorted(set(v) & set(w))
            if len(ids) < 2:
                continue
            n += 1
            choices = []
            for s, t in itertools.permutations(ids, 2):
                prior = np.sign(means[a] - means[b])
                picked = np.r_[prior, np.sign(v[s] - w[s])]
                margin = v[t][-1] - w[t][-1]
                agreement = 0.5 + 0.5 * picked * np.sign(margin)
                utility = (v[t][-1] + w[t][-1] + picked * margin) / 2
                choices.append(np.stack([agreement, utility]))
                probes += 1
            row.append(np.mean(choices, axis=0))
        if row:
            prompts.append(key)
            gains.append(np.mean(row, axis=0))
    arr = np.array(gains)
    band = bands_for(prompts)
    out = {
        "eligible_prompt_count": len(groups),
        "candidate_pairs_with_sufficient_score_margin": dpo,
        "same_worker_pairs": n,
        "n_independent_permutations": probes,
        "used_prompts": len(prompts),
    }
    for i, metric in enumerate(["agreement", "selected_rating"]):
        out[metric] = {
            "absolute": {
                name: interval(band, arr[:, i, j]) for j, name in enumerate(names)
            },
            "minus_model_prior": {
                name: interval(band, arr[:, i, j] - arr[:, i, 0])
                for j, name in enumerate(names)
                if j > 0
            },
        }
    return out


if __name__ == "__main__":
    Path("broad.json").write_text(json.dumps(rates(load()), indent=2) + "\n")
