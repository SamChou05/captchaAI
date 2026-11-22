"""Cross-fit OPPO shortlisted comparisons, rotating one original rater as input."""

import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("RESTORATION_CODE", str(HERE.parent)))
from analyze import evaluate, fit, scores
from inputs import HERE as RESTORATION
from inputs import A, B, load
from observers import predictions

REPS = 1000
SEED = 31540
DEPLOYABLE = ["rqi_lr", "musiq", "topiq_nr"]
FAMILIES = ["oppo", "oppo_codex", "previous", "compact", "full"]


def arrays():
    d = load()
    with (HERE / os.environ.get("FEATURE_TABLE", "features.csv")).open() as f:
        table = list(csv.DictReader(f))
    with gzip.open(RESTORATION / "automatic.csv.gz", "rt") as f:
        old = list(csv.DictReader(f))
    keys = lambda t: [(v["group"], v["slot"], v["source_hash"]) for v in t]
    assert keys(table) == keys(old) and len(table) == 800
    extra = {}
    for name in DEPLOYABLE + ["rqi_gt"]:
        col = (
            name + "_native"
            if os.getenv("RQI_NATIVE_ONLY") and name.startswith("rqi")
            else name
        )
        vals = np.array([float(r[col]) for r in table]).reshape(200, 4)
        assert np.isfinite(vals).all()
        extra[name] = (vals[:, A] - vals[:, B])[d["best"]][:, None]
    new = np.column_stack([extra[name] for name in DEPLOYABLE])
    prior = d["feat"][d["best"]]
    oppo = prior[:, :1]
    codex = predictions(d)[:, None]
    features = dict(
        oppo=oppo,
        oppo_codex=np.column_stack([oppo, codex]),
        previous=np.column_stack([prior, codex]),
        compact=np.column_stack([oppo, codex, new]),
        full=np.column_stack([prior, codex, new]),
        privileged=np.column_stack([d["priv"][d["best"]], codex, new, extra["rqi_gt"]]),
    )
    features["nr_only_addition"] = np.column_stack(
        [prior, codex, extra["musiq"], extra["topiq_nr"]]
    )
    features["full_plus_rqi_gt"] = np.column_stack([features["full"], extra["rqi_gt"]])
    features["oppo_rqi_codex"] = np.column_stack([oppo, extra["rqi_lr"], codex])
    features.update(extra)
    votes = d["votes"][d["best"]]
    target = 0.5 + 0.25 * (votes.sum(axis=1)[:, None] - votes)
    cols = {"human": votes[:, :, None]}
    for name, x in features.items():
        cols[name] = np.repeat(x[:, None], 3, axis=1)
        if name in FAMILIES or name in [
            "privileged",
            "nr_only_addition",
            "full_plus_rqi_gt",
            "oppo_rqi_codex",
            "rqi_lr",
        ]:
            cols[name + "_human"] = np.concatenate(
                [cols[name], votes[:, :, None]], axis=-1
            )
    return d, cols, target, np.abs(oppo[:, 0])


def heldout(features, train, test, target, penalty):
    x = features[train].reshape(-1, features.shape[-1])
    weights = fit(x, target[train].ravel(), len(train) / penalty)
    return scores(expit(features[test] @ weights), target[test]).mean(1)


def nested(fold, features, target, suffix, gap=None):
    values = np.zeros((200, 2))
    chosen = []
    for i in range(5):
        train = np.flatnonzero(fold != i)
        test = np.flatnonzero(fold == i)
        errors = {}
        eligible = train
        families = FAMILIES
        if gap is not None:
            eligible = train[np.argsort(gap[train], kind="stable")[:40]]
            families = FAMILIES + ["rqi_lr", "oppo_rqi_codex"]
        for family in families:
            name = family + suffix
            for penalty in [1, 10]:
                error = []
                for j in np.unique(fold[train]):
                    inside = train[fold[train] != j]
                    validate = eligible[fold[eligible] == j]
                    error.extend(
                        heldout(features[name], inside, validate, target, penalty)[:, 1]
                    )
                errors[name, penalty] = np.mean(error)
        name, penalty = min(errors, key=errors.get)
        values[test] = heldout(features[name], train, test, target, penalty)
        chosen.append([name, penalty])
    return values, chosen


def subsets(ids, pristine, gap):
    low = ids[np.argsort(gap[ids], kind="stable")[:50]]
    return dict(
        all=ids,
        close=low,
        all_no_gt=ids[~pristine[ids]],
        close_no_gt=low[~pristine[low]],
    )


def delta(values, groups):
    return {k: values[v].mean(0) * [100, -1] for k, v in groups.items()}


def compute():
    d, features, target, gap = arrays()
    fold = d["fold"]
    pristine = d["pristine"]
    scored = {k: evaluate(fold, x, target) for k, x in features.items()}
    scored["nested"], selected = nested(fold, features, target, "")
    scored["nested_human"], selected_human = nested(fold, features, target, "_human")
    scored["conditional"], conditional = nested(fold, features, target, "", gap)
    scored["conditional_human"], conditional_human = nested(
        fold, features, target, "_human", gap
    )
    group_ids = np.arange(200)
    groups = subsets(group_ids, pristine, gap)
    res = dict(
        metrics_order=["agreement", "brier"],
        interval_order=["point", "low", "high"],
        contrast_units=["gain_pp", "brier_reduction"],
        seed=SEED,
        reps=REPS,
        n={k: len(v) for k, v in groups.items()},
        nested_choices=dict(
            automatic=selected,
            human=selected_human,
            conditional=conditional,
            conditional_human=conditional_human,
        ),
        metrics={
            k: {name: x[ids].mean(0).tolist() for name, x in scored.items()}
            for k, ids in groups.items()
        },
    )
    votes = features["human"][groups["close"], :, 0]
    rqi_sign = np.sign(features["rqi_lr"][groups["close"], 0, 0])
    agrees = (votes == rqi_sign[:, None]).sum(axis=1)
    res["close_vote_ties"] = int((votes == 0).sum())
    res["close_raters_agreeing_with_rqi_0_to_3"] = np.bincount(
        agrees, minlength=4
    ).tolist()
    raw = scores(expit(features["rqi_lr"][..., 0]), target).mean(1)
    assert np.array_equal(raw[:, 0], scored["rqi_lr"][:, 0])
    rng = np.random.default_rng(SEED)
    trials = {}
    for rep in range(REPS + 1):
        ids = rng.integers(200, size=200) if rep else group_ids
        samples = subsets(ids, pristine, gap)
        count = np.bincount(ids, minlength=200)
        refitted = {
            k: evaluate(fold, features[k], target, count)
            for k in [
                "full",
                "full_human",
                "oppo_codex",
                "oppo_codex_human",
                "previous",
                "compact",
                "compact_human",
                "rqi_lr",
                "rqi_lr_human",
            ]
        }
        contrasts = {
            family + "_human_gain_fixed": scored[family + "_human"] - scored[family]
            for family in FAMILIES
            + [
                "privileged",
                "nested",
                "nr_only_addition",
                "full_plus_rqi_gt",
                "conditional",
                "rqi_lr",
                "oppo_rqi_codex",
            ]
        }
        contrasts["human_vs_rqi_fixed"] = scored["human"] - scored["rqi_lr"]
        primary = refitted["full_human"] - refitted["full"]
        previous = refitted["oppo_codex_human"] - refitted["oppo_codex"]
        contrasts.update(
            full_human_gain_refit=primary,
            compact_human_vs_rqi_refit=refitted["compact_human"] - refitted["rqi_lr"],
            rqi_vs_compact_refit=refitted["rqi_lr"] - refitted["compact"],
            compact_human_gain_refit=refitted["compact_human"] - refitted["compact"],
            rqi_lr_human_gain_refit=refitted["rqi_lr_human"] - refitted["rqi_lr"],
            oppo_codex_human_gain_refit=previous,
            change_in_human_gain_refit=primary - previous,
            full_vs_oppo_codex_refit=refitted["full"] - refitted["oppo_codex"],
            full_vs_previous_refit=refitted["full"] - refitted["previous"],
        )
        for name, values in contrasts.items():
            effects = delta(values, samples)
            effects["close50_policy"] = effects["close"] / 4
            for subset, effect in effects.items():
                trials.setdefault(name, {}).setdefault(subset, []).append(effect)
    res["contrasts"] = {
        name: {
            k: np.column_stack(
                [x[0], *np.quantile(x[1:], [0.025, 0.975], axis=0)]
            ).tolist()
            for k, x in cols.items()
        }
        for name, cols in trials.items()
    }
    return res


if __name__ == "__main__":
    (HERE / os.environ.get("RESULT_TABLE", "results.json")).write_text(
        json.dumps(compute(), indent=2) + "\n"
    )
