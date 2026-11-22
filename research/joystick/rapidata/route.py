"""Cross-scene routing with equally budgeted human votes and no test-pair votes."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from panel import bootstrap
from prior import FOLDS, ROOT, bt, coefficients, data, matrices


def pairs(d):
    rng = np.random.default_rng(674)
    y = d["y"]
    models = ["global", "command", "flow_command"]
    output = {}
    for budget, n in [(64, 100), (256, 100), ("all", 1)]:
        pred = np.full((3, len(y), n), np.nan)
        for fold in range(FOLDS):
            train = d["folds"] != fold
            test = ~train
            x = matrices(d, train)
            for i in range(n):
                if budget == "all":
                    subset = train
                    labels = y[subset]
                else:
                    subset = rng.choice(
                        np.flatnonzero(train), size=budget, replace=False
                    )
                    labels = (rng.random(budget) < y[subset]).astype(float)
                for j, (m, penalty) in enumerate([(0, 1), (1, 2), (4, 4)]):
                    pred[j, test, i] = bt(x[m], labels, subset, penalty)[test]
        agree = (0.5 + np.sign(pred - 0.5) * (y[None, :, None] - 0.5)).mean(2)
        brier = (pred**2 + y[None, :, None] * (1 - 2 * pred)).mean(2)
        res = {}
        boot = bootstrap(d["group"])
        for i, m in enumerate(models):
            mask = np.ones(len(y), bool)
            res[m] = {
                "agree": float(agree[i].mean()),
                "brier": float(brier[i].mean()),
                "gain_vs_global": boot(agree[i] - agree[0], mask),
            }
        np.savez(ROOT / f"route_{budget}.npz", agree=agree, brier=brier)
        output[budget] = res
        print(budget, {m: round(res[m]["agree"], 3) for m in models}, flush=True)
    return output


def six(d):
    # Generator tournament, with direct evaluation on held-out replays when
    # the release contains the pair of nominees. A tie of nominees scores 0.5.
    rows = d["raw"]
    lookup = {}
    keys = {}
    models = sorted({v[f"model{i}"] for v in rows for i in (1, 2)})
    commands = sorted({v["action"] for v in rows})
    for i, v in enumerate(rows):
        k = (v["scene"], v["action"])
        keys[k] = d["folds"][i]
        lookup[k, v["model1"], v["model2"]] = d["y"][i]
        lookup[k, v["model2"], v["model1"]] = 1 - d["y"][i]

    def nominate(idx, labels, features, use_command):
        beta = coefficients(features, labels, idx, 2 if use_command else 1)
        strength = np.tile(beta[:6, None], (1, 8))
        if use_command:
            strength += beta[6:].reshape(6, 8)
        return {c: models[j] for c, j in zip(commands, strength.argmax(0))}

    # Each selection is counted once per new (scene, command), not once per existing matchup.
    rng = np.random.default_rng(878)
    output = {}
    full = []
    for budget, rep in [(64, 100), (256, 100), ("all", 1)]:
        scores = {k: [] for k in keys}
        for fold in range(FOLDS):
            train = d["folds"] != fold
            features = matrices(d, train)
            for _ in range(rep):
                if budget == "all":
                    idx = train
                    labels = d["y"][idx]
                else:
                    idx = rng.choice(np.flatnonzero(train), budget, replace=False)
                    labels = (rng.random(budget) < d["y"][idx]).astype(float)
                overall = nominate(idx, labels, features[0], False)
                specific = nominate(idx, labels, features[1], True)
                for k, index in keys.items():
                    if index != fold:
                        continue
                    first, second = specific[k[1]], overall[k[1]]
                    same = first == second
                    frac = 0.5 if same else lookup.get((k, first, second))
                    scores[k].append((same, frac))
                    if budget == "all":
                        full.append(
                            {
                                "scene": k[0],
                                "action": k[1],
                                "global_model": second,
                                "command_model": first,
                                "share": frac,
                            }
                        )
        # Missing head-to-heads are bounded and reported, and left out of measured win shares.
        v = [(same, share) for entries in scores.values() for same, share in entries]
        both = [share for same, share in v if share is not None]
        changed = [share for same, share in v if share is not None and not same]
        output[budget] = {
            "requests": len(keys),
            "draws": rep,
            "changes": sum(not same for same, _ in v) / rep,
            "measured_changes": len(changed) / rep,
            "coverage": len(both) / len(v),
            "observed_share": float(np.mean(both)),
            "changed_share": float(np.mean(changed)) if changed else None,
            "missing_bounds": [
                sum(both) / len(v),
                (sum(both) + len(v) - len(both)) / len(v),
            ],
        }
        print("six", budget, output[budget], flush=True)
    (ROOT / "nominees.json").write_text(json.dumps(full, indent=2))
    return output


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        d = data()
        result = {"pair": pairs(d), "six": six(d)}
    (ROOT / "routing.json").write_text(json.dumps(result, indent=2))
