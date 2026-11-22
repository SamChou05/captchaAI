"""Cross-fit option probabilities for the parent's partial-credit experiment."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from contrastive import embed, fit
from learn import basis, getdata, matrices

SOURCE = "https://raw.githubusercontent.com/garciakathy/bgs-finetuning/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity/all_triplets.csv"
LOCAL = Path(
    "bgs-finetuning-fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity/all_triplets.csv"
)


def read_trials(rows):
    if LOCAL.exists():
        path = LOCAL
    else:
        import requests

        path = Path("all_triplets.csv")
        if not path.exists():
            r = requests.get(SOURCE, timeout=45)
            r.raise_for_status()
            path.write_bytes(r.content)
    with path.open() as src:
        data = list(csv.DictReader(src))
    assert len(data) == 49484
    lookup = {r["id"]: i for i, r in enumerate(rows)}
    names = {}
    position = Counter()
    answers = defaultdict(dict)
    total = Counter()
    for rec in data:
        alias = rec["participation"]
        person = names.setdefault(alias, len(names))
        position[person] += 1
        stimuli = [int(rec[f"stim{k}_name"]) for k in (1, 2, 3)]
        if len(set(stimuli)) != 3 or any(i not in lookup for i in stimuli):
            continue
        ordered = sorted(stimuli)
        k = tuple(lookup[s] for s in ordered)
        choice = int(rec["choice"])
        response = {
            "person": person,
            "choice": ordered.index(choice),
            "stimulus": choice,
            "seconds": float(rec["response_time"]),
            "ordinal": position[person],
            "block": rec["task"],
            "block_trial": int(rec["trial"]),
            "presented": stimuli,
        }
        total[k] += 1
        answers[k].setdefault(person, response)
    assert len(answers) == 15090
    return answers, total


def temperature(x, y):
    z = x - x.mean(axis=-1, keepdims=True)
    relevant = z[np.arange(len(y)), y]

    def error(arg):
        return np.mean(logsumexp(z * arg, axis=-1) - relevant * arg)

    return float(minimize_scalar(error, bounds=(0.0, 12.0), method="bounded").x)


def run():
    torch.set_num_threads(2)
    rows, _, raw, *_ = getdata()
    answers, total = read_trials(rows)
    selected = [k for k, a in answers.items() if len(a) >= 3]
    assert len(selected) == 961
    np.random.default_rng(30692).shuffle(selected)
    selected.sort(key=lambda k: len(answers[k]) < 4)
    train = np.asarray(
        [[*k, a["choice"], a["person"]] for k, b in answers.items() for a in b.values()]
    )
    output = []
    for first in range(0, len(selected), 12):
        held = selected[first : first + 12]
        vids = np.unique(held)
        people = sorted(set.union(*(set(answers[v]) for v in held)))
        keep = ~np.isin(train[:, :3], vids).any(axis=1) & ~np.isin(train[:, 4], people)
        obs = train[keep]
        ids = np.unique(obs[:, :3])
        assert not set(people) & set(obs[:, 4]) and not set(vids) & set(ids)
        sim, _, bank = basis(raw, ids)
        tr = matrices(obs)
        test = matrices(np.array(held))
        direct = {
            k: sim[k][test] for k in ["ensemble", "auto", "vision", "pose", "human"]
        }
        direct["human_caption"] = direct.pop("human")
        xx = bank[tr]
        x = (xx - xx.mean(axis=1, keepdims=True)).reshape(-1, bank.shape[-1])
        gram = x.T @ x + 0.1 * len(x) * np.eye(x.shape[-1], dtype=np.float32)
        y = obs[:, 3]
        # Six times the raw KRR score approximates softmax-scale logits.
        w = np.linalg.solve(
            gram, x.T @ (np.eye(3, dtype=np.float32)[y] - 1 / 3).ravel()
        )
        direct["historical_ridge"] = 6 * (bank[test] @ w)
        embedding = embed(sim["ensemble"], ids)
        teacher = sim["ensemble"][tr].argmax(axis=1)
        for name, target in [
            ("historical_contrastive", y),
            ("synthetic_contrastive", teacher),
        ]:
            direct[name] = fit(embedding, tr, target)[test] / 0.25
        beta = temperature(sim["ensemble"][tr], y)
        direct["calibrated_ensemble"] = beta * direct["ensemble"]
        for i, v in enumerate(held):
            raw_score = {
                k: (a[i] - a[i].mean()).astype(float).tolist()
                for k, a in direct.items()
            }
            prob = {k: softmax(x).tolist() for k, x in raw_score.items()}
            output.append(
                {
                    "triple": [rows[j]["id"] for j in v],
                    "split": [rows[j]["split"] for j in v],
                    "votes": list(answers[v].values()),
                    "source_count": total[v],
                    "n_training": len(y),
                    "fold": first // 12,
                    "scores": raw_score,
                    "probs": prob,
                }
            )
        if first % 120 == 0:
            print(first, flush=True)
    path = Path("panels.jsonl.part")
    path.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in output))
    path.replace("panels.jsonl")


if __name__ == "__main__":
    run()
