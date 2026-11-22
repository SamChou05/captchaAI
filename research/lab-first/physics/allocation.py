"""Does a lab gain by collecting a tap from several visitors on diverse matchups?"""

import json
from pathlib import Path

import numpy as np

from evaluate import DRAWS, FOUR, PRIOR_POOL, bootstrap, folds, matrix, ridge, score


def allocations(rows):
    rng = np.random.default_rng(67495)
    all_counts = [np.array([r["input"]] + [z[1:] for z in r["blind"]]) for r in rows]
    for _ in range(DRAWS):
        source = []
        outcomes = []
        for match in all_counts:
            index = rng.permutation(len(match))
            source.append(match[index[:3]])
            held = match[index[3:]]
            outcomes.append((held[:, :, 0] / held.sum(2)).mean(0))
        counts = np.array(source)
        ps = {}
        for k in (1, 3, 5):
            votes = rng.hypergeometric(counts[:, :, :, 0], counts[:, :, :, 1], k) / k
            margin = votes[:, :, 0] - votes[:, :, 1]
            ps[f"same_{2 * k}"] = margin[:, 0]
            ps[f"diverse_{6 * k}"] = margin.mean(axis=1)
            if k == 1:
                ps["same_1"] = np.where(
                    rng.integers(2, size=len(rows)),
                    2 * votes[:, 0, 0] - 1,
                    1 - 2 * votes[:, 0, 1],
                )
        yield np.array(outcomes), ps


def experiment(rows):
    group, splits = folds(rows)
    bands = bootstrap(group)
    choices = PRIOR_POOL + ["wm_min", "wm_sparse"]
    arrays = {"best": matrix(rows, choices), "mix": matrix(rows, FOUR)}
    trial = {}

    def append(name, value):
        trial.setdefault(name, []).append(value)

    for y, signals in allocations(rows):
        diff = y[:, 0] - y[:, 1]
        append("random", score(y, 0))
        for name, signal in signals.items():
            append("standalone_" + name, score(y, np.sign(signal)))
        for k in choices:
            append("fixed_" + k, score(y, np.sign(matrix(rows, [k])[:, 0])))
        for name, x in arrays.items():
            prior = np.empty(len(y))
            after = {k: np.empty(len(y)) for k in signals}
            for tr, te in splits:
                if name == "best":
                    ix = np.argmax((diff[tr, None] * np.sign(x[tr])).mean(axis=0))
                    feature = x[:, [ix]]
                else:
                    feature = x
                prior[te] = ridge(feature, diff, tr, te, True)
                for k, taps in signals.items():
                    after[k][te] = ridge(
                        np.column_stack([feature, taps]), diff, tr, te, True
                    )
            append(name, score(y, np.sign(prior)))
            for arm, decision in after.items():
                append(name + "_" + arm, score(y, np.sign(decision)))
    trial = {k: np.array(v) for k, v in trial.items()}
    result = {"wins": {k: bands(v) for k, v in trial.items()}}
    for name in ("standalone", "best", "mix"):
        baseline = trial["random"] if name == "standalone" else trial[name]
        result[name + "_gain"] = {
            k: bands(trial[name + "_" + k] - baseline) for k in signals
        }
        result[name + "_diversity_effect_6"] = bands(
            trial[name + "_diverse_6"] - trial[name + "_same_6"]
        )
    # Paired diagnostic against strongest individual feature found in the full panel.
    # This is an optimistic post-hoc baseline and not the deployable selector above.
    best = max(choices, key=lambda k: trial["fixed_" + k].mean())
    result["posthoc_best_feature"] = best
    result["mix_vs_posthoc_best"] = {
        k: bands(trial["mix_" + k] - trial["fixed_" + best]) for k in signals
    }
    return result


if __name__ == "__main__":
    data = json.loads(Path("records.json").read_text())
    Path("allocation.json").write_text(json.dumps(experiment(data), indent=2) + "\n")
