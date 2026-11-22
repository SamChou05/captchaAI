"""Replay matched preference-prediction and policy success comparisons."""

import json
from pathlib import Path

import numpy as np

N_BOOT = 10000


def boot_policy(a, training, reset):
    return a[training[:, :, None], reset[:, None, :]].mean((1, 2))


def policy(d):
    seed = np.random.default_rng(85211)
    training = seed.integers(0, 5, (N_BOOT, 5))
    reset = seed.integers(0, 24, (N_BOOT, 24))
    rates = {}
    boots = {}
    for label, values in d.items():
        if not label.startswith("success__"):
            continue
        name = label.split("__")[1]
        assert values.shape == (5, 24)
        t = d["steps__" + name]
        assert np.all(t[~values] == 300)
        rates[name] = {
            "rate": float(values.mean()),
            "successes": int(values.sum()),
            "n": int(values.size),
            "successes_per_seed": values.sum(1).tolist(),
            "mean_steps_including_failures": float(t.mean()),
        }
        boots[name] = boot_policy(values, training, reset)
    pairs = [("human", x) for x in rates if x not in ("human", "human_raw")]
    pairs += [("hybrid32", k) for k in ("ensemble", "codex", "dense_raw")]
    if "human_raw" in rates:
        pairs += [
            ("human_raw", k)
            for k in ("ensemble_raw", "codex_raw", "sparse_raw", "dense_raw", "human")
        ]
    ci = {
        a + " vs " + b: np.percentile(boots[a] - boots[b], [2.5, 97.5]).tolist()
        for a, b in pairs
    }
    return {"metrics": rates, "paired95": ci}


def weights(groups):
    idx, c = np.unique(groups, return_inverse=True)
    c = c.reshape(groups.shape)
    n = len(idx)
    rng = np.random.default_rng(61705)
    w = rng.multinomial(n, np.ones(n) / n, N_BOOT)
    # Dyadic bootstrap by source demonstration. A pair is weighted by the
    # multiplicities of both demonstrations.
    p = w[:, c[:, 0]] * np.where(c[:, 0] == c[:, 1], 1, w[:, c[:, 1]])
    return p.astype(float)


def pref(d, mask):
    truth = d["choice__human"][mask]
    decided = truth != 0.5
    out = {}
    bs = {}
    w = weights(d["groups"][mask])
    for key, pred in d.items():
        if not key.startswith(("choice__", "reward__")) or key in {
            "choice__human",
            "choice__hybrid32",
        }:
            continue
        p = np.atleast_2d(pred)[:, mask]
        correct = (0.5 + 0.5 * np.sign(p - 0.5) * np.sign(truth - 0.5)).mean(0)
        loss = np.square(p - truth).mean(0)
        out[key] = {
            "decisive_accuracy": float(correct[decided].mean()),
            "mean_squared_error": float(loss.mean()),
        }
        den = w[:, decided].sum(1)
        bs[key] = np.divide(
            w[:, decided] @ correct[decided],
            den,
            out=np.full(len(den), np.nan),
            where=den > 0,
        )
    bounds = {}
    for k in (
        "reward__codex",
        "reward__grasp_move",
        "reward__ensemble",
        "choice__codex",
        "choice__ensemble",
    ):
        bounds[k] = np.nanpercentile(bs["reward__human"] - bs[k], [2.5, 97.5]).tolist()
    return {
        "pairs": int(mask.sum()),
        "decisive": int(decided.sum()),
        "scores": out,
        "human_reward_minus_control95": bounds,
    }


def run(d):
    g = d["groups"]
    train = d["fold"] == "train"
    assert set(g[train].flatten()).isdisjoint(g[~train].flatten())
    grip = d["stats"][:, :, 3].astype(bool)
    outcomes = d["success"]
    m = ~train
    key = m & (grip.sum(1) == 1)
    signal = grip[:, 0].astype(float)
    checked = {}
    for name in ("human", "codex", "qwen", "video", "grasp_move", "ensemble"):
        y = d["choice__" + name]
        checked[name] = float(
            np.mean(np.sign(y[key] - 0.5) == np.sign(signal[key] - 0.5))
        )
    subsets = {
        "heldout": m,
        "mh": d["fold"] == "test_mh",
        "ph": d["fold"] == "test_ph",
        "both_grasp": m & grip.all(1),
        "equal_task_outcomes": m & (outcomes[:, 0] == outcomes[:, 1]),
        "visual_state_disagree": m
        & (np.sign(d["choice__codex"] - 0.5) != np.sign(d["choice__grasp_move"] - 0.5)),
    }
    return {
        "counts": {
            "train": int(train.sum()),
            "test": int(m.sum()),
            "heldout_task_successes_per_pair": np.bincount(
                outcomes.sum(1)[m], minlength=3
            ).tolist(),
            "heldout_caught_per_pair": np.bincount(
                grip.sum(1)[m], minlength=3
            ).tolist(),
            "unique_resets": len(set(d["reset_hashes"])),
        },
        "grasp_key_proxy": {"cases": int(key.sum()), "exact_label_match": checked},
        "preferences": {k: pref(d, v) for k, v in subsets.items()},
        "policy": policy(d),
    }


if __name__ == "__main__":
    import sys

    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("evidence.npz")
    )
    with np.load(path) as file:
        d = dict(file)
    print(json.dumps(run(d), indent=2))
