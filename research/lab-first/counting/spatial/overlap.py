"""Joint audit of the exposed check and the residual placement decision.

The presence model sees no trusted totals. The lab uses its key to route absent
cases automatically, and predicts placement only for known-positive images.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import folds, forecasts, hot, resamples, ridge


def probability(z):
    return np.clip(z, 0, 1)


def inputs(d):
    n = len(d["total"])
    q = d["qwen_total"]
    cod = d["codex_staged"]
    raw = np.column_stack(
        [
            np.ones(n),
            q[:, 0],
            np.log(q[:, 0] + 1e-7) / 5,
            d["qwen_anchor"][:, 1],
            d["qwen_direct"][:, 0],
            d["qwen_staged"][:, 0],
            d["qwen_threeway"][:, 0],
            cod[:, 0] == 0,
            cod[:, 1] == 1,
            cod[:, 2] > 0,
            d["codex_direct"] > 0,
            d["gd_scores"],
        ]
    )
    if "molmo_total" in d:
        raw = np.column_stack(
            [
                raw,
                d["molmo_total"] == 0,
                d["molmo_points_total"] == 0,
                d["molmo_anchor"] == 1,
                d["molmo_direct"] > 0,
            ]
        )
    lex = np.column_stack([hot(d["noun"]), hot(d["anchor"]), hot(d["side"])])
    return raw, np.column_stack([raw, lex])


def presence(d):
    """Average out-of-fold probabilities over ten prompt-group partitions."""
    y = d["total"] > 0
    reg, joint = inputs(d)
    n = len(y)
    scores = np.zeros((3, n))
    seed = np.random.default_rng(88120)
    for rep in range(10):
        fold = folds(d["dataset_id"], seed)
        for i in range(5):
            b = fold == i
            a = ~b
            scores[0, b] += probability(ridge(reg[a], y[a], reg[b], 2)) / 10
            scores[1, b] += probability(ridge(joint[a], y[a], joint[b], 2)) / 10
            clf = ExtraTreesClassifier(
                n_estimators=48,
                min_samples_leaf=4,
                max_features=0.65,
                random_state=i + rep,
            )
            scores[2, b] += clf.fit(joint[a], y[a]).predict_proba(joint[b])[:, 1] / 10
    estimates = {
        "Codex staged": (d["codex_staged"][:, 0] > 0).astype(float),
        "Qwen three options": 1 - d["qwen_threeway"][:, 0],
        "Visual ridge": scores[0],
        "Joint ridge": scores[1],
        "Joint trees": scores[2],
        "Combined": scores.mean(axis=0),
    }
    if "molmo_total" in d:
        estimates["Molmo numeric"] = (d["molmo_total"] > 0).astype(float)
    return estimates


def total_check(d, lab):
    """Longer variant explicitly asking for total as well as placement."""
    _, basic = inputs(d)
    k = d["total"]
    n = len(k)
    prods = k > 0
    counts = {
        "Codex": d["codex_staged"][:, 0].clip(max=3),
        "Qwen": d["qwen_total"].argmax(1).clip(max=3),
        "Molmo": d["molmo_total"].clip(max=3),
    }
    eye = np.eye(4)
    x = np.column_stack(
        [
            basic,
            d["qwen_total"][:, :4],
            *[eye[v] for v in counts.values()],
            eye[d["molmo_points_total"].clip(max=3)],
        ]
    )
    z = np.zeros((n, 4))
    seed = np.random.default_rng(24871)
    for _ in range(10):
        fold = folds(d["dataset_id"], seed)
        for i in range(5):
            ix = fold == i
            z[ix] += ridge(x[~ix], eye[k[~ix]], x[ix], 2) / 10
    counts["Calibrated"] = z.argmax(1)
    totals = d["answers"][:, 0, 3:]
    allowed = totals[prods] == k[prods, None]
    auto = (lab["Model"] > 0.5) == lab["Target"]
    post = (lab["One review"] > 0.5) == lab["Target"]
    delta = ((post.astype(float) - auto) * allowed).mean(1)
    out = {}
    for name, s in counts.items():
        err = s != k
        keep = err[prods]
        out[name] = {
            "quantity_pass": float((~err).mean()),
            "missed": int(err.sum()),
            "productive_missed": int(keep.sum()),
            "items_helped": int(np.sum(keep & (delta > 0))),
            "items_harmed": int(np.sum(keep & (delta < 0))),
        }
    return {"worker_quantity_pass": float(np.mean(totals == k[:, None])), "models": out}


def placement(d):
    # The asset-side router already knows K=0 or K>0. Only K>0 images supply
    # the unknown bit about all targets being on the specified side.
    keep = d["total"] > 0
    loc = {k: v[keep] for k, v in d.items()}
    totals = loc["answers"][:, 0, :]
    answer = loc["answers"][:, 2, :]
    n = len(answer)
    # The proposed action says all of the objects *the reviewer sees* meet the relation.
    yes = (totals > 0) & (totals == answer)
    observed = yes[:, 3:].astype(float)
    passes = totals[:, 3:] > 0
    # First three workers establish the key. All placement answers for this test
    # prompt stay hidden apart from the single new review.
    k = loc["total"]
    raw = forecasts(loc)
    vals = [v[np.arange(n), k] for v in raw.values()]
    features = np.column_stack(
        [
            np.ones(n),
            hot(k),
            hot(loc["side"]),
            *vals,
            loc["gd_min_dist"],
            loc["gd_scores"],
        ]
    )
    known = loc["codex_known"][np.arange(n), k]

    def base_fit(a, b):
        # Prior is the direct forecast from a reader who received the trusted totals.
        labels = yes[a].mean(1) - known[a]
        return probability(known[b] + ridge(features[a], labels, features[b], 5))

    machine = np.zeros(n)
    new = np.zeros((n, 2))
    lambdas = []
    seed = np.random.default_rng(58110)
    draws = 32
    for _ in range(draws):
        fold = folds(loc["dataset_id"], seed)
        for i in range(5):
            te = np.where(fold == i)[0]
            tr = np.where(fold != i)[0]
            p = base_fit(tr, te)
            # Estimate the value of a random accepted reviewer on training prompts.
            # Internal forecasts exclude the group each reviewer is rating.
            inner = np.zeros(n)
            for b in range(5):
                if b == i:
                    continue
                test = tr[fold[tr] == b]
                train = tr[fold[tr] != b]
                inner[test] = base_fit(train, test)
            # Blend review and model by a held-out Brier-optimal convex weight.
            x = (observed[tr] - inner[tr, None]) * passes[tr]
            residual = observed[tr, ::-1] - inner[tr, None]
            weight = np.clip((x * residual).sum() / max(1e-8, (x * x).sum()), 0, 1)
            lambdas.append(weight)
            machine[te] += p / draws
            new[te] += (
                p[:, None] + weight * (observed[te] - p[:, None]) * passes[te]
            ) / draws
    target = observed[:, ::-1]
    # A second baseline shows what existing full relation panels can do on the
    # same image, applicable only when those answers were also bought previously.
    key_panel = yes[:, :3].mean(1)
    data = {
        "Target": target,
        "Known Codex": np.repeat(known[:, None], 2, axis=1),
        "Model": np.repeat(machine[:, None], 2, axis=1),
        "One review": new,
        "Human alone": observed,
        "Known relation panel": np.repeat(key_panel[:, None], 2, axis=1),
    }
    return data, float(np.mean(lambdas))


def decision(vals, idx, groups):
    if not idx.any():
        return {}
    y = vals["Target"][idx]
    w = resamples(groups[idx])
    scores = {}
    uncertainty = {}
    for name, estimate in vals.items():
        if name == "Target":
            continue
        p = estimate[idx]
        correct = np.where(p == 0.5, 0.5, ((p > 0.5) == y).astype(float)).mean(1)
        error = np.square(p - y).mean(1)
        z = np.column_stack((correct, error))
        scores[name] = z.mean(0).tolist()
        uncertainty[name] = w @ z
    bounds = {}
    for comp in ("Model", "Known Codex"):
        bounds[comp] = np.percentile(
            uncertainty["One review"] - uncertainty[comp], [2.5, 97.5], axis=0
        ).T.tolist()
    return {
        "n": int(idx.sum()),
        "prompts": len(np.unique(groups[idx])),
        "scores": scores,
        "delta95": bounds,
    }


def curation(values, misses, uncertain, groups):
    n = len(misses)
    cap = round(0.4 * n)
    auto = values["Model"][:, 0]
    order = np.argsort(-auto)
    target_mask = np.zeros(n, bool)
    target_mask[order[cap - 32 : cap + 32]] = True
    policies = {
        "Machine": np.zeros(n, bool),
        "Review gate misses": misses,
        "Review uncertain gates": uncertain,
        "Review threshold": target_mask,
        "Review all": np.ones(n, bool),
    }
    rng = np.random.default_rng(988471)
    repeats = 1000
    rows = np.arange(n)
    pred = {k: np.zeros((n, 2)) for k in policies}
    for _ in range(repeats):
        reviewer = rng.integers(0, 2, n)
        updated = values["One review"][rows, reviewer]
        y = values["Target"][rows, reviewer]
        tie = rng.random(n)
        for name, mask in policies.items():
            scores = np.where(mask, updated, auto)
            selected = np.lexsort((tie, -scores))[:cap]
            pred[name][selected, 0] += y[selected]
            pred[name][selected, 1] += 1
    result = {}
    w = resamples(groups)
    mach = w @ pred["Machine"]
    for name, s in pred.items():
        bs = w @ s
        diff = bs[:, 0] / bs[:, 1] - mach[:, 0] / mach[:, 1]
        result[name] = {
            "positive_images_reviewed": int(policies[name].sum()),
            "retained": cap,
            "value": s[:, 0].sum() / s[:, 1].sum(),
            "delta95": np.percentile(diff, [2.5, 97.5]).tolist(),
        }
    return result


def run(d):
    gates = presence(d)
    positive = d["total"] > 0
    lab, weight = placement(d)
    results = {}
    for key, s in gates.items():
        wrong = (s > 0.5) != positive
        over = wrong[positive]
        baseline = (lab["Model"] > 0.5) == lab["Target"]
        new = (lab["One review"] > 0.5) == lab["Target"]
        delta = (new.astype(float) - baseline).mean(1)
        results[key] = {
            "presence_pass": float((~wrong).mean()),
            "missed": int(wrong.sum()),
            "productive_missed": int(over.sum()),
            "positive_items_helped": int(np.sum(over & (delta > 0))),
            "positive_items_harmed": int(np.sum(over & (delta < 0))),
            "lab_accuracy_delta_over_all_gate_misses": float(
                delta[over].sum() / max(1, wrong.sum())
            ),
        }
    # List each gate above, and stress-test the one with the highest observed accuracy.
    best = max(results, key=lambda k: results[k]["presence_pass"])
    failures = ((gates[best] > 0.5) != positive)[positive]
    uncertain = np.zeros(len(positive), bool)
    uncertain[np.argsort(np.abs(gates["Combined"] - 0.5))[:64]] = True
    narrow = uncertain[positive]
    worker = (d["answers"][:, 0, 3:] > 0) == positive[:, None]
    group = d["dataset_id"][positive]
    masks = {
        "all positives": np.ones(positive.sum(), bool),
        "single target": d["total"][positive] == 1,
        "multiple targets": d["total"][positive] > 1,
        "present gate misses": failures,
        "present gate uncertain": narrow,
    }
    tests = {name: decision(lab, mask, group) for name, mask in masks.items()}
    return {
        "exact_total_gate": total_check(d, lab),
        "gate_methods": results,
        "best_observed": best,
        "label_weight": weight,
        "worker_presence_pass": worker.mean(),
        "hard64_worker_pass": worker[uncertain].mean(),
        "hard64_machine_pass": (
            (gates["Combined"][uncertain] > 0.5) == positive[uncertain]
        ).mean(),
        "spatial_metrics": ["agreement", "brier"],
        "all_on_side": tests,
        "curation": curation(lab, failures, narrow, group),
    }


if __name__ == "__main__":
    with np.load(Path(__file__).with_name("cases.npz")) as archive:
        data = dict(archive)
    print(json.dumps(run(data), indent=2))
