"""Select between generated takes using a randomly assigned human judgment."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def inputs():
    order = pd.read_csv("OS.csv")
    inclusion = pd.read_csv("IS.csv")
    keys = ["wavname", "text", "listener_id"]
    assert order[keys].equals(inclusion[keys])
    anchor = inclusion[inclusion["anchor label"]].groupby("listener_id").score.mean()
    keep = order.listener_id.map(anchor) < order["in AudioCaps"].map(
        {"train": 2, "test": 1}
    )
    assert order[keep].groupby("in AudioCaps").size().to_dict() == {
        "train": 7641,
        "test": 5865,
    }
    order["inclusion"] = inclusion.score
    manifest = pd.read_csv("clips.csv")
    data = order[keep].merge(manifest, on=["wavname", "text"], validate="many_to_one")
    assert data.wavname.nunique() == len(manifest) == 196
    assert data.groupby("text").wavname.nunique().eq(2).all()
    rel = pd.read_csv("REL.csv")
    rel = rel[rel["in RELATE dataset"] != "excluded"].merge(
        manifest, on=["wavname", "text"]
    )
    quality = rel.groupby("wavname").score.mean()
    tags = pd.read_csv("tags.csv").set_index("wavname")
    omni = pd.read_json("clips-qwen.jsonl", lines=True).set_index("wavname")
    assert (
        tags.index.is_unique
        and omni.index.is_unique
        and set(tags.index) == set(omni.index) == set(manifest.wavname)
    )
    probs = np.stack(omni.probabilities)
    assert np.allclose(probs.sum(axis=1), 1)
    f = tags.copy()
    f["omni"] = pd.Series(probs @ [0, 2, 5, 8, 10], index=omni.index)
    f["omni_high"] = pd.Series(probs[:, 3:].sum(axis=1), index=omni.index)
    gen = pd.get_dummies(f.index.str.split("/").str[1], dtype=float)
    gen.index = f.index
    f = f.join(gen)
    return data, quality, f, list(tags.columns), list(gen.columns)


def trials(data, rel, f):
    rows = []
    for text, group in data.groupby("text"):
        os = group.pivot(index="listener_id", columns="wavname", values="score")
        inc = group.pivot(index="listener_id", columns="wavname", values="inclusion")
        assert os.shape[1] == 2 and not os.isna().any().any()
        if len(os) < 2:
            continue
        for side in [0, 1]:
            a, b = os.columns[side], os.columns[1 - side]
            features = {"diff_" + k: v for k, v in (f.loc[a] - f.loc[b]).items()}
            features.update({"rated_" + k: v for k, v in f.loc[a].items()})
            for listener in os.index:
                h, other = os.at[listener, a], os.at[listener, b]
                target = os.drop(index=listener)
                rows.append(
                    dict(
                        prompt=text,
                        w=1 / (len(os) * 2),
                        listener=listener,
                        high=int(h >= 8),
                        exact=int(h == 10),
                        rating=h,
                        paired=h - other,
                        included=int(inc.at[listener, a] >= 8),
                        A=target[a].mean(),
                        B=target[b].mean(),
                        accept=(target[a] >= 8).mean(),
                        REL_A=rel.get(a, np.nan),
                        REL_B=rel.get(b, np.nan),
                        **features,
                    )
                )
    return pd.DataFrame(rows)


def fit(train, test, columns, y):
    weights = train.w.to_numpy()
    scaler = StandardScaler().fit(train[columns], sample_weight=weights)
    model = Ridge(alpha=10).fit(
        scaler.transform(train[columns]), y, sample_weight=weights
    )
    return model.predict(scaler.transform(test[columns]))


def evaluate(train, test, tag, gen):
    direct = {
        "random": np.zeros(len(test)),
        "qwen": test.diff_omni,
        "efficientat": test.diff_ordered,
        "temporal_contrast": test.diff_contrast,
        "one_bit_alone": 2 * test.high - 1,
        "two_ratings_alone": test.paired,
    }
    base = [c for c in train if c.startswith(("diff_", "rated_"))]
    simple = ["diff_" + c for c in gen] + ["diff_omni"]
    methods = {
        "prior_qwen": simple,
        "prior_qwen_bit": simple + ["high"],
        "generator_prior": ["diff_" + c for c in gen],
        "fitted_detector": ["diff_" + c for c in tag],
        "automatic": base,
        "one_bit": base + ["high"],
        "exact_bit": base + ["exact"],
        "one_rating": base + ["rating"],
        "inclusion_bit": base + ["included"],
        "two_ratings": base + ["paired"],
    }
    for method, features in methods.items():
        direct[method] = fit(train, test, features, train.A - train.B)
    outcomes = {}
    for key, (a, b) in {
        "order": (test.A, test.B),
        "relevance": (test.REL_A, test.REL_B),
    }.items():
        outcomes[key] = (
            pd.DataFrame(
                {
                    name: ((a + b) + np.sign(score) * (a - b)) / 2
                    for name, score in direct.items()
                }
            )
            .groupby(test.prompt)
            .mean()
            .dropna()
        )
    rated = [c for c in base if c.startswith("rated_")]
    simple = ["rated_" + g for g in gen] + ["rated_omni"]
    probabilities = {"qwen": test.rated_omni_high}
    for name, cols in {
        "generator_prior": ["rated_" + g for g in gen],
        "prior_qwen": simple,
        "prior_qwen_bit": simple + ["high"],
        "automatic": rated,
        "one_bit": rated + ["high"],
        "inclusion_bit": rated + ["included"],
    }.items():
        probabilities[name] = fit(train, test, cols, train.accept).clip(0, 1)
    outcomes["brier"] = (
        pd.DataFrame(
            {
                name: p**2 + (1 - 2 * p) * test.accept
                for name, p in probabilities.items()
            }
        )
        .groupby(test.prompt)
        .mean()
    )
    outcomes["agreement"] = (
        pd.DataFrame(
            {
                name: 0.5 + np.sign(p - 0.5) * (test.accept - 0.5)
                for name, p in {**probabilities, "single_listener": test.high}.items()
            }
        )
        .groupby(test.prompt)
        .mean()
    )
    return outcomes


def summarize(table):
    draws = np.random.default_rng(20261121).integers(
        len(table), size=(10000, len(table))
    )

    def ci(delta):
        values = delta.to_numpy()
        return [
            float(values.mean()),
            *np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
        ]

    return {
        "prompts": len(table),
        "scores": table.mean().to_dict(),
        "vs_automatic": {
            c: ci(table[c] - table.automatic) for c in table if c != "automatic"
        },
        "bit_vs_prior": ci(table.one_bit - table.generator_prior),
        "bit_vs_qwen": ci(table.one_bit - table.qwen),
        "vs_inclusion": ci(table.one_bit - table.inclusion_bit),
        "simple_increment": ci(table.prior_qwen_bit - table.prior_qwen),
    }


def run():
    data, rel, f, tag, gen = inputs()
    reports = {}
    folds = []
    for side in ["test", "train"]:
        target = data[data["in AudioCaps"] == side]
        source = data[
            (data["in AudioCaps"] != side) & ~data.listener_id.isin(target.listener_id)
        ]
        assert not set(source.text) & set(target.text)
        train = trials(source, rel, f)
        test = trials(target, rel, f)
        outcome = evaluate(train, test, tag, gen)
        reports[side] = dict(
            training_prompts=train.prompt.nunique(),
            evaluation_listeners=test.listener.nunique(),
            original_ratings=len(target),
            **{k: summarize(v) for k, v in outcome.items()},
        )
        folds.append(outcome)
    reports["pooled"] = {
        k: summarize(pd.concat([fold[k] for fold in folds])) for k in folds[0]
    }
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
