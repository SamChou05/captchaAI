"""Bootstrap paired recognition differences by held-out session (Russian by word)."""

import json

import numpy as np

DRAW_COUNT = 5000
LANGUAGES = ["german", "azerty", "spanish"]
PAIRS = [
    ("ideal", "reference"),
    ("gate_accepted", "reference"),
    ("gate_cost_matched", "calibration_human"),
    ("gate_cost_matched", "gate_random_retained_count"),
]
for family in ("calibration", "adapter"):
    PAIRS.extend(
        (family + "_human", k)
        for k in (
            "reference",
            "calibration_published",
            family + "_geometry",
            family + "_geometry8",
            family + "_residual",
            family + "_residual8",
        )
    )
PAIRS.append(("adapter_human_large", "reference"))


def bootstrap(group, values, seed):
    _, g = np.unique(group, return_inverse=True)
    n = g.max() + 1
    size = np.bincount(g)
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, g, values)
    rng = np.random.default_rng(seed)
    p = np.full(n, 1 / n)
    result = []
    for _ in range(DRAW_COUNT // 500):
        weights = rng.multinomial(n, p, 500)
        result.append(weights @ totals / (weights @ size)[:, None])
    return np.concatenate(result), (totals / size[:, None]).mean(axis=0)


def metrics(info, means, keys, boots, balanced):
    rates = {
        k: {"top1": a[0], "top3": a[1], "group_macro": b}
        for k, a, b in zip(keys, means, balanced)
    }
    diff = {}
    for a, b in PAIRS:
        if a not in rates or b not in rates:
            continue
        delta = rates[a]["top1"] - rates[b]["top1"]
        trials = boots[:, keys.index(a)] - boots[:, keys.index(b)]
        diff[a + " minus " + b] = {
            "delta": delta,
            "ci95": np.quantile(trials, [0.025, 0.975]).tolist(),
        }
    return {**info, "rates": rates, "differences": diff}


def analyze():
    f = np.load("scores.npz")
    result = {}
    by_slice = {}
    for i, l in enumerate(LANGUAGES + ["russian", "russian_full", "russian_extra"]):
        prefix = l + "::"
        data = {k.removeprefix(prefix): f[k] for k in f if k.startswith(prefix)}
        keys = [k.removeprefix("rate_") for k in data if k.startswith("rate_")]
        arr = np.stack([data["rate_" + k] for k in keys], axis=1)
        report = json.loads(str(data["meta"]))
        masks = {
            "all": np.ones(len(arr), bool),
            "short": data["short"],
            "rare": data["rare"],
            "ideal_miss": ~data["rate_ideal"][:, 0].astype(bool),
        }
        for name, mask in masks.items():
            groups = data["cluster"][mask]
            nwords = len(set(data["label"][mask]))
            info = {
                "n": int(mask.sum()),
                "words": nwords,
                "groups": len(set(groups)),
                "median_ms": float(np.median(data["ms"][mask])),
            }
            boots, weighted = bootstrap(groups, arr[mask, :, 0], 516721 + i)
            means = arr[mask].mean(axis=0)
            report[name] = metrics(info, means, keys, boots, weighted)
            if l in LANGUAGES:
                by_slice.setdefault(name, []).append((keys, means, boots, weighted))
        result[l] = report
    result["macro"] = {}
    for name, values in by_slice.items():
        assert all(keys == values[0][0] for keys, *others in values)
        means, boots, weighted = [
            np.mean([v[idx] for v in values], axis=0) for idx in (1, 2, 3)
        ]
        result["macro"][name] = metrics({}, means, values[0][0], boots, weighted)
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
