"""Post-result comparisons with equal historical data or split-screen training alone."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from contrastive import embed
from learn import basis, getdata, labels, matrices
from report import bootstrap
from teacher import pools
from train import DRAWS, SEED, draw, fit_batch, hot, prob, summarize


def run():
    torch.set_num_threads(2)
    _, trials, raw, train, _, _ = getdata()
    del raw["human"]
    groups, other = pools(trials["train"])
    n = len(groups)
    cases = np.asarray([g[0] for g in groups])
    extra = np.asarray([g[0] for g in other])
    hcounts = np.asarray([hot(labels(g)).sum(axis=0) for g in other])
    assert hcounts.sum() == 7832
    test = trials["new_test"]
    y = hot(labels(test))
    test_ix = matrices(test)
    sim, _, _ = basis(raw, train)
    x = embed(sim["ensemble"], train)
    teacher = np.load("transfer/teacher.npz")
    assert np.array_equal(teacher["targets"], cases[:, :3])
    scores = {
        "fixed": sim["ensemble"][matrices(cases)],
        "historical": teacher["logits"],
    }
    results = {}
    w = bootstrap(test)
    for variant in ["history", "split_only"]:
        rng = np.random.default_rng(SEED)
        acc, brier = defaultdict(list), defaultdict(list)
        for _ in range(DRAWS):
            _, arms = draw(groups, other, rng, scores)
            counts = {
                name: val[:n]
                for name, val in arms.items()
                if name == "screen" or (name.startswith("all/") and name != "all/extra")
            }
            base = counts["screen"]
            restricted = np.where(base > 0, scores["historical"], -np.inf)
            counts["all/history_without_probe"] = base + hot(restricted.argmax(axis=1))
            if variant == "split_only":
                # Failure on a two-option screen identifies the unique third option.
                # Compare knowing all pass/fail bits with knowing each accepted answer.
                failed = counts["all/human"].sum(axis=1) == 2
                invalid = (base == 0).astype(np.float32)
                bit = failed[:, None] * invalid
                for name in ["status", "historical", "soft_history", "human"]:
                    counts["bits/" + name] = counts["all/" + name] + bit
                take = (base > 0).sum(axis=1) == 2
                assert np.array_equal(
                    counts["bits/human"][take], counts["all/keep_rejected"][take]
                )
            data = np.array(list(counts.values()))
            if variant == "history":
                items = np.concatenate([cases, extra])
                history = np.broadcast_to(hcounts, (len(counts), *hcounts.shape))
                data = np.concatenate([data, history], axis=1)
            else:
                split = (base > 0).sum(axis=1) == 2
                items = cases[split]
                data = data[:, split]
            v = fit_batch(x, matrices(items), data)
            p = prob(v[:, test_ix[0], test_ix[1]] / 0.25)
            for i, name in enumerate(counts):
                acc[name].append((p[i].argmax(axis=1) == labels(test)).astype(float))
                brier[name].append(((p[i] - y) ** 2).sum(axis=1))
        results[variant] = {"accuracy": summarize(acc, w), "brier": summarize(brier, w)}
        print(variant, flush=True)
    Path("transfer/sensitivity.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
