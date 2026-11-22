"""Test the value of one reviewer's occlusion flag on unseen source slides."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.special import expit

THRESHOLDS = [-1, 0.05, 0.1, 0.2, 0.4, 1]
VERSIONS = ["alignment", "layout"]


def load():
    data = pd.read_csv(
        "measurements.csv.gz", dtype={"id": str, "original": str, "family": str}
    )
    sizes = data.groupby("family").size()
    assert sizes.eq(3).all() and data.id.is_unique
    model = pd.DataFrame(map(json.loads, Path("qwen.jsonl").read_text().splitlines()))
    model["margin"] = model.yes - model.no
    data = data.merge(
        model[["id", "margin"]], on="id", how="left", validate="one_to_one"
    )
    # Include the unmodified slide as a reference available to the editing agent.
    reference = data.set_index("id").margin
    data["original_margin"] = data.original.map(reference)
    data["delta_margin"] = data.margin - data.original_margin
    data["fold"] = data.order % 3
    return data


def fit(train, targets, kind):
    if kind == "raw_qwen":
        return expit(targets.margin.to_numpy())
    columns = [
        k
        for k in targets
        if k not in ["family", "order", "id", "original", "votes", "fold"]
    ]
    if kind == "geometry_ocr":
        columns = [k for k in columns if "margin" not in k]
    model = CatBoostRegressor(
        iterations=160,
        depth=4,
        learning_rate=0.06,
        l2_leaf_reg=4,
        loss_function="RMSE",
        verbose=False,
        random_seed=870,
        thread_count=2,
        allow_writing_files=False,
    )
    model.fit(train[columns], train.votes / 3, cat_features=["source", "version"])
    return np.clip(model.predict(targets[columns], thread_count=2), 0, 1)


def oof(dev, kind):
    result = pd.Series(np.nan, index=dev.index)
    for f in sorted(dev.fold.unique()):
        use = dev.fold == f
        result.loc[use] = fit(dev[~use], dev[use], kind)
    return dev.assign(risk=result)


def ci(values):
    values = np.asarray(values)
    rng = np.random.default_rng(1471)
    index = rng.integers(len(values), size=(5000, len(values)))
    estimates = values[index].mean(1)
    return {
        "mean": float(values.mean()),
        "interval": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }


def decisions(rows):
    a, b = [rows[rows.version == k].set_index("family").sort_index() for k in VERSIONS]
    assert a.index.equals(b.index)
    preferred = a.risk <= b.risk
    result = pd.DataFrame(
        {
            "gap": abs(a.risk - b.risk),
            "source": a.source,
            "alignment": a.votes,
            "layout": b.votes,
        }
    )
    for col in ["id", "risk", "votes", "margin"]:
        result["chosen_" + col] = np.where(preferred, a[col], b[col])
        result["other_" + col] = np.where(preferred, b[col], a[col])
    return result


def benefit(selected, other):
    # Switch iff the randomly drawn annotator flagged the selected render.
    # Score the other two on that render and all three on the alternative.
    return selected / 3 * ((selected - 1) / 2 - other / 3)


def gain(decision, flag):
    s, t = decision.chosen_votes, decision.other_votes
    if flag == "human":
        return benefit(s, t)
    if flag == "machine":
        return (decision.chosen_margin > 0) * (s - t) / 3
    raise ValueError(flag)


def threshold(dev, flag):
    gains = gain(dev, flag)
    return max(THRESHOLDS, key=lambda cutoff: (gains * (dev.gap <= cutoff)).mean())


def selection(d, has_qwen):
    cutoff = d.human_cutoff
    automatic_cutoff = d.machine_cutoff
    query = d.gap <= cutoff
    s = d.chosen_votes
    t = d.other_votes
    automatic = s / 3
    improvement = gain(d, "human") * query
    second_model = gain(d, "machine") * (d.gap <= automatic_cutoff)
    # One answer from a different sampled family in the same source, in expectation.
    donors = d[query].groupby("source").chosen_votes
    unrelated = (donors.transform("sum") - s[query]) / (
        3 * (donors.transform("size") - 1)
    )
    placebo = (s - t) / 3 * unrelated.reindex(s.index).fillna(0)
    output = {
        "n_pairs": len(d),
        "always_alignment": float(d.alignment.mean() / 3),
        "always_layout": float(d.layout.mean() / 3),
        "fixed_version_risk": float(d.fixed.mean() / 3),
        "random_choice": float((s + t).mean() / 6),
        "auto_risk": float(automatic.mean()),
        "thresholds": cutoff.unique().tolist(),
        "query_fraction": float(query.mean()),
        "switch_fraction": float((query * s / 3).mean()),
        "one_flag_risk": float((automatic - improvement).mean()),
        "gain": ci(improvement),
        "always_ask_gain": ci(gain(d, "human")),
        "unrelated_flag_risk": float((automatic - placebo).mean()),
        "qwen_flag_thresholds": automatic_cutoff.unique().tolist(),
        "qwen_flag_risk": float((automatic - second_model).mean()),
        "gain_over_qwen_flag": ci(improvement - second_model),
        "by_source": {name: ci(sub) for name, sub in improvement.groupby(d.source)},
        "helps": int((improvement > 0).sum()),
        "harms": int((improvement < 0).sum()),
    }
    if not has_qwen:
        for name in ("qwen_flag_thresholds", "qwen_flag_risk", "gain_over_qwen_flag"):
            output.pop(name)
    possible = []
    for chosen in (s, s.where(s != 1, 0)):
        for other in (t, t.where(t != 1, 0)):
            possible.append((benefit(chosen, other) * query).to_numpy())
    output["gain_bounds_if_weak_negative_counts_unknown"] = [
        float(np.min(possible, axis=0).mean()),
        float(np.max(possible, axis=0).mean()),
    ]
    return output


def brier_terms(rows):
    k = rows.votes
    rate = k / 3
    brier = rows.risk**2 - 2 * rows.risk * rate + rate
    cross = rows.risk**2 - 2 * rows.risk * rate + k * (k - 1) / 6
    return brier, cross


def prediction(rows):
    alpha = rows.alpha
    base, cross = brier_terms(rows)
    delta = 2 * alpha * cross - alpha**2 * base
    return {
        "n_slides": len(rows),
        "report_rate": rows.votes.mean() / 3,
        "majority_rate": (rows.votes >= 2).mean(),
        "auto_brier": base.mean(),
        "flag_weights": alpha.unique().tolist(),
        "one_flag_brier": (base - delta).mean(),
        "gain": ci(delta.groupby(rows.family).mean()),
        "peer_alone_brier": (rows.votes * (3 - rows.votes) / 3).mean(),
    }


def experiment(data, kind, split):
    pairs = []
    predictions = []
    if split == "reserved":
        tests = [data.order >= 100]
    else:
        tests = [data[split] == k for k in sorted(data[split].unique())]
    for test in tests:
        dev = data[~test]
        held = data[test]
        assert not set(dev.family) & set(held.family)
        # A different partition for inner calibration when outer tests use hash ranks.
        inner = dev.assign(fold=(dev.order // 3) % 3) if split == "fold" else dev
        train = oof(inner, kind)
        rows = held.assign(risk=fit(dev, held, kind))
        d = decisions(train)
        chosen = decisions(rows)
        chosen["fixed"] = chosen[min(VERSIONS, key=lambda v: d[v].mean())]
        chosen["human_cutoff"] = threshold(d, "human")
        chosen["machine_cutoff"] = threshold(d, "machine")
        pairs.append(chosen)
        for versions in (VERSIONS, ["nojitter"]):
            b, c = brier_terms(train[train.version.isin(versions)])
            alpha = np.clip(c.mean() / b.mean(), 0, 1)
            rows.loc[rows.version.isin(versions), "alpha"] = alpha
        predictions.append(
            rows[["family", "source", "version", "id", "votes", "risk", "alpha"]]
        )
    pairs = pd.concat(pairs)
    rows = pd.concat(predictions)
    has_qwen = data.margin.notna().all()
    summary = {
        "selection": selection(pairs, has_qwen),
        "edited": prediction(rows[rows.version != "nojitter"]),
        "original": prediction(rows[rows.version == "nojitter"]),
    }
    if split == "reserved" or (kind == "full" and split == "fold"):
        pairs.to_csv(f"{split}_decisions.csv", index=False)
        rows.to_csv(f"{split}_predictions.csv", index=False)
    return summary


def analyze(data):
    subset = data[data.order < 80]
    assert len(subset) == 720 and subset.margin.notna().all()
    full = data.assign(margin=np.nan, original_margin=np.nan, delta_margin=np.nan)
    results = {"reserved_geometry_ocr": experiment(full, "geometry_ocr", "reserved")}
    for kind in ["raw_qwen", "geometry_ocr", "full"]:
        results["matched_" + kind] = experiment(subset, kind, "fold")
    results["source_disjoint_full"] = experiment(subset, "full", "source")
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for key, x in results.items():
        y = x["selection"]
        print(
            key,
            y["auto_risk"],
            y["one_flag_risk"],
            y["gain"],
            x["edited"]["gain"],
            flush=True,
        )


if __name__ == "__main__":
    analyze(load())
