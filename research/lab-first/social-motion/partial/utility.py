"""Does the identity of an accepted choice improve prediction of a fourth person's choice?"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen import blocks, rate, records, resample, roles


def build(row, k):
    features = []
    targets = []
    weights = []
    tags = []
    outcomes = list(roles(row, k))
    models = row["probs"]
    auto = np.array(models["ensemble"])
    hist = np.array(models["historical_contrastive"])
    for refs, visitor, target in outcomes:
        keep = refs > 0
        if keep.sum() != 2 or not keep[visitor["choice"]]:
            continue
        probability = auto * keep
        probability /= probability.sum()
        pseudo = np.eye(3)[probability.argmax()]
        chosen = np.eye(3)[visitor["choice"]]
        positions = np.argsort([row["triple"].index(i) for i in visitor["presented"]])
        # Information common to both arms includes that the visitor chose an
        # acceptable answer. Only the last column discloses which answer.
        x = np.column_stack(
            [
                refs / k,
                keep,
                auto,
                models["auto"],
                models["vision"],
                models["pose"],
                probability,
                positions == 0,
                positions == 2,
                pseudo,
                chosen,
            ]
        )
        features.append(x - x.mean(axis=0))
        targets.append(target)
        weights.append(1 / len(outcomes))
        tags.append(
            [
                not keep[auto.argmax()],
                not keep[hist.argmax()],
                visitor["seconds"] <= 5,
                visitor["seconds"] <= 10,
            ]
        )
    if not features:
        return None
    x = np.array(features)
    y = np.array(targets)
    w = np.array(weights)
    gram = np.einsum("i,ijk,ijl->kl", w, x, x)
    rhs = np.einsum("i,ijk,ij->k", w, x, y - 1 / 3)
    return x, y, w, np.array(tags), gram, rhs


def normalize(s):
    v = np.maximum(s, 0.01)
    return v / v.sum(-1, keepdims=True)


def metrics(p, y):
    tied = np.isclose(p, p.max(axis=1, keepdims=True), atol=1e-10, rtol=0)
    top = (tied * y).sum(1) / tied.sum(1)
    loss = 1 + (p * p - 2 * y * p).sum(1)
    bits = -(y * np.log2(np.maximum(p, 1e-12))).sum(1)
    return np.column_stack([top, loss, bits])


def predictions(rows, k):
    built = [build(r, k) for r in rows]
    valid = [i for i, v in enumerate(built) if v is not None]
    triples = [set(r["triple"]) for r in rows]
    gram = np.stack([built[i][4] for i in valid])
    rhs = np.stack([built[i][5] for i in valid])
    mass = np.array([built[i][2].sum() for i in valid])
    source_ids = blocks(rows)
    output = []
    for i in valid:
        pool = np.array(
            [
                source_ids[i] != source_ids[t]
                and not triples[i].intersection(triples[t])
                for t in valid
            ]
        )
        assert pool.any()
        x, y, w, tags, _, _ = built[i]
        cov = gram[pool].sum(0)
        label = rhs[pool].sum(0)
        var = cov.diagonal() / (3 * mass[pool].sum())
        # Fixed penalty 10 after variance standardization, numeric floor for
        # invariant inputs. Centering ensures symmetry across response options.
        cov = cov + 10 * np.diag(np.maximum(var, 1e-8))
        predictions = {}
        for key, end in [
            ("prior_and_scores", 9),
            ("also_pseudo", 10),
            ("plus_choice", 11),
        ]:
            beta = np.linalg.solve(cov[:end, :end], label[:end])
            predictions[key] = normalize(1 / 3 + x[:, :, :end] @ beta)
        h = np.array(rows[i]["probs"]["historical_contrastive"])
        for name in ["also_pseudo", "plus_choice"]:
            predictions["blend_" + name] = (predictions[name] + h) / 2
        # Direct human-trained control. Lacking the current user's choice,
        # the lab can restrict its best historical guess to the two accepted
        # options. For proper scores, combine two pseudocounts with the
        # prescreen responses, retaining support for the rejected option.
        key_counts = (x[:, :, 0] + 1 / 3) * k
        allowed = key_counts > 0.1
        predictions["historical_prior"] = (2 * h + key_counts) / (2 + k)
        predictions["historical_restricted"] = normalize(allowed * h)
        predictions["copy_visitor"] = normalize(x[:, :, -1] + 1 / 3)
        scores = {name: metrics(p, y) for name, p in predictions.items()}
        output.append((i, w, tags, scores, int(pool.sum())))
    return output


def analyze(rows, k):
    # Derive reference sets prior to restricting on the visitor's response.
    rows = [r for r in rows if len(r["votes"]) >= k + 2]
    scores = predictions(rows, k)
    panels = resample(rows)
    out = {
        "n": len(rows),
        "n_provide_accepted_ambiguous": len(scores),
        "calibration_items_range": [
            min(s[-1] for s in scores),
            max(s[-1] for s in scores),
        ],
    }
    conditions = ["all", "fixed_wrong", "historical_wrong", "by_5s", "by_10s"]
    # Shared-video sensitivity. Remove every item containing each stimulus.
    stimuli = sorted({i for r in rows for i in r["triple"]})
    exclude = np.array([[t not in r["triple"] for r in rows] for t in stimuli])
    local = {v: i for i, v in enumerate(stimuli)}
    rng = np.random.default_rng(604)
    multiplier = rng.exponential(size=(len(panels), len(stimuli)))
    multi = panels.astype(float)
    for slot in range(3):
        multi *= multiplier[:, [local[r["triple"][slot]] for r in rows]]
    for cond, condition in enumerate(conditions):
        mass = np.zeros(len(rows))
        stats = {name: np.zeros((len(rows), 3)) for name in scores[0][3]}
        for i, w, tags, points, _ in scores:
            weights = w if cond == 0 else w * tags[:, cond - 1]
            mass[i] = weights.sum()
            for name, s in points.items():
                stats[name][i] = weights @ s
        arms = {}
        contrasts = {}
        measures = ["agreement", "brier", "logloss_bits"]
        for name, v in stats.items():
            arms[name] = dict(
                zip(measures, (v.sum(0) / mass.sum()).tolist(), strict=True)
            )
        for a, b in [
            ("plus_choice", "also_pseudo"),
            ("plus_choice", "prior_and_scores"),
            ("blend_plus_choice", "blend_also_pseudo"),
            ("plus_choice", "historical_prior"),
            ("plus_choice", "historical_restricted"),
            ("plus_choice", "copy_visitor"),
        ]:
            diff = stats[a] - stats[b]
            vals = {
                key: rate(diff[:, j], mass, panels) for j, key in enumerate(measures)
            }
            vals["panel_and_stimulus"] = {
                key: rate(diff[:, j], mass, multi) for j, key in enumerate(measures)
            }
            sensitivity = exclude @ diff[:, 1] / (exclude @ mass)
            vals["leave_one_stimulus_out_brier_range"] = [
                sensitivity.min(),
                sensitivity.max(),
            ]
            contrasts[a + " minus " + b] = vals
        out[condition] = {
            "mass_all_trials": mass.mean(),
            "arms": arms,
            "delta": contrasts,
        }
    return out


if __name__ == "__main__":
    rows = records()
    print(json.dumps({str(k): analyze(rows, k) for k in (2, 3)}, indent=2))
