"""Human first-click performance and automated controls on exactly the same menu items."""

import json
from pathlib import Path

import numpy as np
from behavior import coarsen
from dataset import Dataset


def run():
    d = Dataset("test")
    idx = np.arange(d.n)
    clicks = {"qwen_seen_menu": d.qmenu.argmax(-1)}
    for j, name in enumerate(d.model_names):
        prob = np.eye(16)[d.models[:, j].argmax(-1)]
        clicks[name] = coarsen(prob[:, None, :], d.inside).argmax(-1)
    clicks["ensemble"] = coarsen(d.machine[:, None, :], d.inside).argmax(-1)
    wrong = ~d.cover[:, 0]
    mask = {"all": np.ones(d.n, bool), "correct_hint": ~wrong, "wrong_hint": wrong}
    # Define a disagreement subset with two frozen models before checking the stronger committee.
    a = d.models[:, list(d.model_names).index("qwen")].argmax(-1)
    b = d.models[:, list(d.model_names).index("densenet161")].argmax(-1)
    mask["generalist_specialist_disagree"] = a != b
    out = {}
    v = d.stats()

    def mean(t, take):
        return np.mean(t[take], axis=0).round(7).tolist()

    for name, take in mask.items():
        x = dict(
            items=int(take.sum()),
            human={k: mean(d.grid(t), take) for k, t in v.items()},
            accuracy={k: mean(z == d.correct, take) for k, z in clicks.items()},
        )
        x["human_accept_hint"] = float(1 - x["human"]["other"][0])
        old = d.history[idx, d.order[:, 0]] / d.history.sum(1)
        x["unaided_agree"] = float(old[take].mean())
        out[name] = x
    tab = d.use
    out["timing"] = dict(
        individual_times="unknown",
        missing_second_step=int((tab["final"] == 16).sum()),
        other_choices=int((tab["click"] == 16).sum()),
    )
    attempts = json.loads(Path("draws.json").read_text())
    out["draws"] = {k: float(np.mean([z[k] for z in attempts])) for k in attempts[0]}
    return out


if __name__ == "__main__":
    Path("profile.json").write_text(json.dumps(run(), indent=2) + "\n")
