"""Replay the Subjects2k transfer and direct-review experiments from frozen model outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
VOTES_URL = (
    "https://huggingface.co/datasets/chaenayo/Subjects2k/resolve/"
    "22d6445550c1b4418110f1bd0f277d75ac1b4bd6/info.json"
)
VOTES_SHA256 = "1d66e82505801b9ab6878f95dea5e9602e6f76a0f467abd139cbdf65634fa2e4"


def read_votes(path):
    if path:
        data = path.read_bytes()
    else:
        with urlopen(VOTES_URL, timeout=45) as response:
            data = response.read()
    assert hashlib.sha256(data).hexdigest() == VOTES_SHA256
    rows = json.loads(data)
    unique = {}
    for row in rows:
        key = row["pair_id"]
        if key in unique:
            assert unique[key]["human_votes"][:3] == row["human_votes"][:3]
        unique[key] = row
    assert len(rows) == 2000 and len(unique) == 1998
    return [unique[k] for k in sorted(unique)], rows


def rank(values):
    return rankdata(values, axis=0) / (len(values) + 1)


def upper_quarter(score, outcome):
    n = round(len(score) / 4)
    cutoff = np.partition(score, -n)[-n]
    above = score > cutoff
    return (outcome[above].sum() + outcome[score == cutoff].mean() * (n - above.sum())) / n


def bootstrap_precision(predictions, outcome, weights):
    budget = np.round(weights.sum(axis=1) / 4)
    values = np.zeros(len(weights))
    for p in predictions:
        order = np.argsort(-p, kind="stable")
        starts = np.r_[0, np.where(np.diff(p[order]))[0] + 1]
        w = weights[:, order]
        totals = np.add.reduceat(w, starts, axis=1)
        sums = np.add.reduceat(w * outcome[order], starts, axis=1)
        # Include any tied predictions at the threshold in proportion to their weight.
        retain = np.clip(budget[:, None] - totals.cumsum(axis=1) + totals, 0, totals)
        values += (retain * sums / np.maximum(totals, 1)).sum(axis=1) / budget
    return values / len(predictions)


def resample_weights(groups, rng, n):
    labels, codes = np.unique(groups, return_inverse=True)
    g = len(labels)
    return rng.multinomial(g, np.ones(g) / g, n)[:, codes]


def fit_readouts(signals, votes, train, test, teacher, codex, automatic):
    n = len(votes)
    features = np.column_stack(
        [np.ones(n), 3.46 * (rank(signals["model"]) - 0.5), signals["vectors"]]
    )
    penalty = 10 * np.eye(features.shape[1])
    penalty[0, 0] = 0
    first_three = np.array([v[:3] for v in votes])
    y = np.array([np.mean(v) for v in votes])[test]
    gold = y >= 0.8
    raw = dict(zip(signals["names"], signals["model"].T))
    preds = {k: [raw[k][test]] for k in ("GPT", "v2C", "v3C", "Qwen")}
    preds["Codex"] = [codex]
    preds["Qwen + ID-Sim"] = [teacher[test]]
    preds["Automatic trio"] = [automatic]

    rng = np.random.default_rng(26212)
    for _ in range(64):
        picks = rng.permutation(train)
        label = first_three[np.arange(n), rng.integers(0, 3, n)]
        for budget in (64, 256, 1024):
            take = picks[:budget]
            x = features[take]
            responses = np.column_stack([label[take], teacher[take]])
            coeff = solve(x.T @ x + penalty, x.T @ responses, assume_a="pos")
            forecasts = features[test] @ coeff
            for source, score in zip(("Human", "Automatic"), forecasts.T):
                key = f"{source} {budget}"
                preds.setdefault(key, []).append(score)
                blended = (rank(codex) + rank(score)) / 2
                preds.setdefault(f"Codex + {key}", []).append(blended)
    table = {}
    for name, forecasts in preds.items():
        table[name] = {
            "top_quarter_yes": np.mean([upper_quarter(p, y) for p in forecasts]),
            "ap": np.mean([average_precision_score(gold, p) for p in forecasts]),
        }
    weights = resample_weights(signals["item_group"][test], rng, 1000)
    updated = bootstrap_precision(preds["Codex + Human 1024"], y, weights)
    bounds = {}
    for baseline in ("Automatic trio", "Codex + Automatic 1024"):
        diff = updated - bootstrap_precision(preds[baseline], y, weights)
        bounds[baseline] = np.quantile(diff, [0.025, 0.975]).tolist()
    return {"scores": table, "top_quarter_delta_95": bounds}


def draw_panel(votes, source, rng):
    n = len(votes)
    if source == "first_three":
        pool = votes[:, :3]
    elif source == "mixed_initial":
        # Given both outcomes and a mixed initial three, the chance of two
        # yes votes is (total yes - 1)/(total votes - 2) by hypergeometric sampling.
        yes = np.nansum(votes, axis=1)
        count = np.isfinite(votes).sum(axis=1)
        middle = rng.random(n) < (yes - 1) / (count - 2)
        pool = np.column_stack([yes > 0, middle, yes == count]).astype(float)
    else:
        pool = votes
    order = rng.random(pool.shape)
    order[np.isnan(pool)] = 2
    panel = np.take_along_axis(pool, np.argsort(order, axis=1), axis=1)
    return panel[:, 0], panel[:, 1], np.nanmean(panel[:, 2:], axis=1)


def review(votes, score, codex, groups):
    rng = np.random.default_rng(258313)
    n = len(votes)
    assert n == 256
    v = np.full((n, 9), np.nan)
    for i, row in enumerate(votes):
        v[i, : len(row)] = row
    table = {}
    for source in ("complete_list", "first_three", "mixed_initial"):
        totals = np.zeros((4, n, 2))
        for _ in range(1000):
            first, second, other = draw_panel(v, source, rng)
            order = np.argsort(-(score + rng.normal(0, 1e-9, n)))
            queried = order[32:96]
            positive_first = np.argsort(-first[queried], kind="stable")
            picked = np.r_[order[:32], queried[positive_first[:32]]]
            for i, chosen in enumerate((order[:64], picked)):
                totals[i, chosen, 0] += other[chosen]
                totals[i, chosen, 1] += 1
            mask = first == second
            for i, estimate in enumerate((codex > 0.5, other), 2):
                totals[i, mask, 0] += np.where(first, estimate, 1 - estimate)[mask]
                totals[i, mask, 1] += 1
        weights = resample_weights(groups, rng, 5000)
        boot = [(weights @ v[:, 0]) / (weights @ v[:, 1]) for v in totals]
        scores = [v[:, 0].sum() / v[:, 1].sum() for v in totals]
        table[source] = {
            "automatic_retained_yes": scores[0],
            "with_64_human_taps_retained_yes": scores[1],
            "delta_95_conditional": np.quantile(boot[1] - boot[0], [0.025, 0.975]).tolist(),
            "matching_reference_fraction": totals[2, :, 1].sum() / (1000 * n),
            "model_matches_reference": scores[2],
            "person_matches_reference": scores[3],
            "match_delta_95": np.quantile(boot[3] - boot[2], [0.025, 0.975]).tolist(),
        }
    return table


def run(path):
    rows, original = read_votes(path)
    with np.load(ROOT / "signals.npz") as f:
        signals = dict(f)
    raw = dict(zip(signals["names"], signals["model"].T))
    assert np.array_equal(raw["GPT"], [r["gpt_score"] for r in rows])
    votes = [r["human_votes"] for r in rows]
    rate = np.array([np.mean(y) for y in votes])
    assert np.array_equal(rate >= 0.8, [r["binary_label"] for r in rows])
    group = signals["item_group"]
    test = np.flatnonzero(np.isfinite(signals["codex"]))
    train = np.flatnonzero(~np.isin(group, group[test]))
    assert (len(train), len(test)) == (1662, 256)
    codex = signals["codex"][test]
    teacher = (rank(raw["Qwen"]) + rank(raw["v3C"])) / 2
    machine = (rank(codex) + rank(teacher[test])) / 2
    keep = signals["qualified"]
    old = {row["pair_id"]: p for row, p in zip(rows, raw["v3C"])}
    return {
        "dataset": {
            "unique_pairs": len(rows),
            "votes": sum(map(len, votes)),
            "unanimous_with_over_three_votes": sum(len(y) > 3 and len(set(y)) == 1 for y in votes),
            "specialist_ap_original_2000": average_precision_score(
                [r["binary_label"] for r in original], [old[r["pair_id"]] for r in original]
            ),
            "qualifying_pairs": int(keep.sum()),
            "qualifying_yes_share": rate[keep].mean(),
            "qualifying_80_percent_pass": np.mean(rate[keep] >= 0.8),
            "train_pairs": len(train),
            "test_pairs": len(test),
            "test_item_names": len(np.unique(group[test])),
        },
        "transfer": fit_readouts(signals, votes, train, test, teacher, codex, machine),
        "direct": review([votes[i] for i in test], machine, codex, group[test]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", type=Path, help="Optional local copy of the published info.json")
    args = parser.parse_args()
    print(json.dumps(run(args.votes), indent=2))
