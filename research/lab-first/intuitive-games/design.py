"""Judge an unseen game design from simulations and a small pilot on that design."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from board import read
from extract import MODEL, UP

TAGS = ["local", "expert", "random"]


def prepare():
    folder = UP / "analysis/final_processed_res/think"

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    pay = load("model_payoff")
    fun = load("llm_funness")["gpt-o1"]
    human = load("human_processed_minimal_filter")
    model = {}
    for k in TAGS:
        with (MODEL / (k + "_model_readout_fun_features.csv")).open() as f:
            model[k] = {r["game_id"]: r for r in csv.DictReader(f)}
    rules = json.loads(Path("rules.json").read_text())
    data = {}
    for idx, r in rules.items():
        key = r["name"]
        row = {}
        for tag in TAGS:
            v = model[tag][key]
            length = float(v["len"])
            row[tag] = [float(v["emd"]), float(v["challenge"]), length, length * length]
        p = [
            np.mean(pay[v][key]["payoff"])
            for v in ["ours", "expert", "depth3", "gpt-o1"]
        ]
        rule = [
            np.log(np.prod(r["shape"])),
            r["N"],
            r["N-for-win"],
            r["diff-win"],
            r["player1-2pieces"],
            r["player2-2pieces"],
        ]
        row["joint"] = (
            [item for k in TAGS for item in row[k]] + p + [np.mean(fun[key])] + rule
        )
        row["o1"] = [np.mean(fun[key]), p[-1]]
        row["sim_payoff"] = p[0]
        row["pre"] = [human["human_fun"][key], human["human_payoff"][key]["payoff"]]
        data[idx] = row
    Path("design_input.json").write_text(json.dumps(data, allow_nan=False))


def cohorts():
    base = read()
    inputs = {
        int(k): v
        for k, v in json.loads(Path("design_input.json").read_text()).items()
        if k != "1"
    }
    games = list(inputs)
    records = defaultdict(list)
    raw = json.loads(Path("matches.json").read_text())
    y = base["y"]
    f = base["x"][np.arange(len(y)), y][:, [0, 1, 3, 4, 10]]
    for j, v in enumerate(raw):
        game = v["game"]
        if game == 1:
            continue
        keep = base["match"] == j
        acts = f[keep]
        entry = dict(v)
        entry["open"] = acts[0]
        entry["three_moves"] = np.r_[acts[0], acts[:3].mean(axis=0)]
        entry["complete"] = np.r_[acts[0], acts.mean(axis=0), v["length"], v["payoff"]]
        records[game].append(entry)
        inputs[game]["fold"] = base["fold"][keep][0]
    # Choose a balanced assignment using counts alone.
    rng = np.random.default_rng(9832)
    total = np.zeros((len(games), 151))
    for i, g in enumerate(games):
        for r in records[g]:
            total[i, r["pair"]] = bool(r["fun"])
    best = None
    for _ in range(3000):
        panel = rng.permutation(151) % 3
        counts = total @ np.eye(3)[panel]
        loss = (counts == 0).sum() * 1e4 + np.var(counts, axis=1).sum()
        if best is None or loss < best:
            best = loss
            chosen = panel
    assert best < 10000
    return games, inputs, records, chosen


def array(games, records, assign, panel, kind):
    values = []
    for game in games:
        a = []
        for r in records[game]:
            idx = r["pair"]
            if assign[idx] != panel:
                continue
            for val in r["fun"] if kind == 0 else [r["payoff"]]:
                a.append([idx, val])
        values.append(np.asarray(a))
    return values


def samples(rng, values, k, n):
    values = np.array(values)
    ix = rng.random((n, len(values))).argsort(axis=-1)[:, :k]
    return values[ix].mean(axis=1).reshape(n, -1)


def features(games, inputs, records, assign, panel, kind, n, rng):
    feats = defaultdict(list)
    panel_vals = array(games, records, assign, panel, kind)
    for game, post in zip(games, panel_vals):
        group = [r for r in records[game] if assign[r["pair"]] == panel]
        p = inputs[game]
        pre = p["pre"][kind]
        prior = p["joint"]
        measures = {}
        select = rng.integers(len(group), size=n)
        for key in ["open", "three_moves", "complete"]:
            measures[key] = np.stack([g[key] for g in group])[select]
        measures["three_open"] = samples(rng, [g["open"] for g in group], 3, n)
        for name, source in [("pre", pre), ("post", post[:, 1])]:
            for k in (1, 3):
                measures[name + str(k)] = samples(rng, source, k, n)
            # Keep the draw schedule aligned to the frozen pilot allocation.
            rng.random((n, len(source)))
            measures[name + "all"] = np.full((n, 1), np.mean(source))
        local = p["local"] + [p["sim_payoff"]]
        feats["local"].append(np.tile(local, (n, 1)))
        x = np.tile(prior, (n, 1))
        feats["joint"].append(x)
        for key, v in measures.items():
            feats[key].append(np.column_stack([x, v]))
    return {key: np.stack(value, axis=1) for key, value in feats.items()}


def fit(x, y, future, fold):
    forecasts = np.full(future.shape[:2], np.nan)
    for k in range(5):
        eligible = fold != k
        a = x[:, eligible].reshape(-1, x.shape[-1])
        target = np.tile(y[eligible], len(x))
        mean = a.mean(axis=0)
        sd = np.maximum(a.std(axis=0), 1e-5)
        z = (a - mean) / sd
        w = np.linalg.solve(
            z.T @ z + np.eye(a.shape[-1]) * (8 * len(x)), z.T @ (target - target.mean())
        )
        forecasts[:, ~eligible] = (future[:, ~eligible] - mean) / sd @ w + target.mean()
    return forecasts


def score(pred, truth, weights, kind):
    selection = pred if kind == 0 else -abs(pred)
    ix = np.argsort(-selection, axis=-1)
    c = np.take_along_axis(weights[:, None, :], ix[None], axis=-1)
    size = 20
    room = size - (c.cumsum(axis=-1) - c)
    chosen = np.minimum(np.maximum(room, 0), c)
    sorted_scores = np.take_along_axis(selection, ix, axis=-1)
    if np.any(np.diff(sorted_scores, axis=-1) == 0):
        cutoff = np.argmax(c.cumsum(-1) >= size, axis=-1, keepdims=True)
        threshold = np.take_along_axis(sorted_scores[None], cutoff, axis=-1)
        above = sorted_scores[None] > threshold
        same = sorted_scores[None] == threshold
        shares = (size - (above * c).sum(-1)) / (same * c).sum(-1)
        chosen = c * (above + shares[..., None] * same)
    target = truth if kind == 0 else abs(truth)
    ranking = (np.take_along_axis(target[:, None, :], ix[None], axis=-1) * chosen).sum(
        axis=-1
    ).mean(axis=1) / 20
    err = truth[:, None, :] - pred[None]
    mae = (abs(err).mean(axis=1) * weights).mean(axis=1)
    mse = ((err * err).mean(axis=1) * weights).mean(axis=1)
    return np.stack([mae, mse, ranking], axis=1)


def evaluate(vars, kind):
    games, inputs, records, assign = vars
    rng = np.random.default_rng(624)
    w = np.vstack([np.ones(151), rng.exponential(size=(1000, 151))])
    items = np.vstack([np.ones(40), rng.multinomial(40, np.full(40, 0.025), size=1000)])
    values = defaultdict(list)
    folds = np.array([inputs[g]["fold"] for g in games])
    sample_sizes = []
    for recipient in range(3):
        historical = (recipient + 1) % 3
        pilot = (recipient + 2) % 3
        target = array(games, records, assign, recipient, kind)
        y = np.array(
            [a[:, 1].mean() for a in array(games, records, assign, historical, kind)]
        )
        means = []
        for a in target:
            mass = w[:, a[:, 0].astype(int)]
            means.append(mass @ a[:, 1] / mass.sum(axis=-1))
            sample_sizes.append(len(a))
        truth = np.stack(means, axis=1)
        training = features(games, inputs, records, assign, pilot, kind, 16, rng)
        test = features(games, inputs, records, assign, pilot, kind, 64, rng)
        models = {key: fit(x, y, test[key], folds) for key, x in training.items()}
        models["o1"] = np.array([inputs[g]["o1"][kind] for g in games])[None]
        if kind == 1:
            models["simulation"] = np.array([inputs[g]["sim_payoff"] for g in games])[
                None
            ]
        for name, v in models.items():
            values[name].append(score(v, truth, items, kind))
    scores = {k: np.asarray(v).mean(axis=0) for k, v in values.items()}
    summary = {
        "min_outcomes": min(sample_sizes),
        "counts_under_three": sum(n < 3 for n in sample_sizes),
        "scores": {k: v[0].round(6).tolist() for k, v in scores.items()},
    }
    delta = {}
    for name, v in scores.items():
        if name in ["local", "joint", "o1", "simulation"]:
            continue
        comparisons = {}
        for ref in ["local", "joint", "o1", "simulation"]:
            if ref not in scores:
                continue
            dd = v - scores[ref]
            comparisons[ref] = (
                np.vstack([dd[0], np.quantile(dd[1:], [0.025, 0.975], axis=0)])
                .T.round(6)
                .tolist()
            )
        delta[name] = comparisons
    summary["delta"] = delta
    return summary


def main():
    data = cohorts()
    out = {
        "metrics": ["mae", "mse", "mean_selected_fun_or_abs_payoff"],
        "fun": evaluate(data, 0),
        "payoff": evaluate(data, 1),
    }
    Path("design.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
