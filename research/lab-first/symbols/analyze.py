"""Choose between the first and last drawing, then measure recognition in other readers."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

WORK = Path(".work")
HUMAN_GUI = dict(
    designer=36.90, comprehension=38.99, balanced_low=34.75, balanced_high=31.57, identifiability=28.30
)


def predictions(file):
    rows = [json.loads(l) for l in Path(file).read_text().splitlines()]
    lookup = {row["id"]: row["logits"] for row in rows}
    assert len(lookup) == len(rows)
    return lookup


def gui():
    panel = json.loads((WORK / "gui.json").read_text())
    pred = predictions("qwen_gui.jsonl")
    assert len(panel) == 405 and panel.keys() == pred.keys()
    result = {}
    for grid, pct in HUMAN_GUI.items():
        rows = [(pred[i], x["key"]) for i, x in panel.items() if x["grid"] == grid]
        assert len(rows) == 81
        logits = np.array([v for v, k in rows])
        keys = np.array([k for v, k in rows])
        result[grid] = dict(
            human_pct=pct,
            qwen_pct=100 * np.mean(logits.argmax(1) == keys),
            qwen_mean_key_probability=softmax(logits, axis=1)[np.arange(len(keys)), keys].mean(),
        )
    return result


def features(scores, key):
    good = scores[np.arange(len(key)), key]
    mask = np.eye(4, dtype=bool)[key]
    other = scores[~mask].reshape(-1, 3)
    return np.column_stack([good - other.max(1), good - other.mean(1)])


def fit(x, y, weight):
    # Logistic forecast of new reader success, weak fixed ridge penalty.
    def loss(w):
        z = x @ w
        value = np.dot(weight, np.logaddexp(0, z) - y * z) + 0.5 * w @ w
        grad = x.T @ (weight * (expit(z) - y)) + w
        return value, grad

    solution = minimize(
        loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400, ftol=1e-12)
    )
    assert solution.success
    return solution.x


def choose(before, after):
    return (after > before) + 0.5 * (after == before)


def decision(score):
    return choose(score[::2], score[1::2])


def reader_counts(rows, group):
    votes = [[r["ok"] for r in row[group]] for row in rows]
    assert all(votes)
    return np.array([np.mean(v) for v in votes])


def ids(items):
    return np.unique(items, return_inverse=True)[1]


def trials(rows):
    out = [
        (i, row["author"], j["reader"], j["ok"], j["ms"], j["trial"], len(row["scrambled40"]))
        for i, row in enumerate(rows)
        for j in row["scrambled40"]
    ]
    item, artist, reader, ok, ms, trial, counts = zip(*out)
    return (
        np.array(item),
        ids(artist),
        ids(reader),
        np.array(ok),
        np.array(ms),
        np.array(trial),
        np.array(counts),
    )


def clustered_bootstrap(artist, reader, numerator, w):
    # Crossed artist and evaluation session weights. Donor sessions nested in artist.
    # Weights are shared across policy comparisons.
    rng = np.random.default_rng(673)
    boot = []
    for _ in range(40):
        a = rng.exponential(size=(100, artist.max() + 1))[:, artist]
        r = rng.exponential(size=(100, reader.max() + 1))[:, reader]
        weights = a * r
        boot.append((weights @ numerator) / (weights @ w))
    boot = np.concatenate(boot)
    return boot


def utility(rows, policies):
    """One unit per pair, equal weight per heldout reader within a sketch."""
    item, artist, reader, ok, ms, trial, counts = trials(rows)
    keys = list(policies)
    prob = np.stack(list(policies.values()), axis=1)
    assert np.all((prob >= -1e-9) & (prob <= 1 + 1e-9))
    w = np.where((item % 2 == 1)[:, None], prob[item // 2], 1 - prob[item // 2]) / counts[:, None]
    assert np.allclose(w.sum(0), len(rows) / 2)
    numerator = w * ok[:, None]
    point = numerator.sum(0) / w.sum(0)
    boot = clustered_bootstrap(artist, reader, numerator, w)
    j = keys.index("auto")
    return {
        name: dict(
            hit_pct=100 * point[i],
            delta_vs_auto_pp=100 * (point[i] - point[j]),
            interval_pp=(100 * np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5])).tolist(),
        )
        for i, name in enumerate(keys)
    }


def key_check(rows, models, donor, auto):
    item, artist, reader, ok, ms, trial, counts = trials(rows)
    masks = {
        "all": np.ones(len(item), bool),
        "first_trial": trial == 0,
        "all_donors_correct": (donor == 1)[item],
        "auto_forecast_90pct": (expit(auto) >= 0.9)[item],
        "donors_correct_qwen_wrong": ((donor == 1) & ~models["qwen"])[item],
        "donors_correct_specialist_wrong": ((donor == 1) & ~models["specialist"])[item],
        "donors_correct_both_wrong": ((donor == 1) & ~models["specialist"] & ~models["qwen"])[item],
    }
    result = {}
    for k, mask in masks.items():
        idx = item[mask]
        if len(idx) == 0:
            result[k] = dict(trials=0)
            continue
        result[k] = dict(
            sketches=len(set(idx)),
            trials=len(idx),
            sessions=len(set(reader[mask])),
            human_hits=int(ok[mask].sum()),
            human_pct=100 * ok[mask].mean(),
            median_s=np.median(ms[mask]) / 1000,
            human_correct_by_3s_pct=100 * np.mean(ok[mask] * (ms[mask] <= 3000)),
            human_correct_by_4s_pct=100 * np.mean(ok[mask] * (ms[mask] <= 4000)),
            **{model + "_pct": 100 * correct[idx].mean() for model, correct in models.items()},
        )
    return result


def main():
    rows = json.loads((WORK / "records.json").read_text())
    for before, after in zip(rows[::2], rows[1::2]):
        assert before["pair"] == after["pair"] and before["last"] == 0 and after["last"] == 1
        assert before["options"] == after["options"]
    cal = np.array([r["split"] == "cal" for r in rows])
    test = [row for row in rows if row["split"] == "test"]
    assert not {r["author"] for r in test} & {r["author"] for r in rows if r["split"] == "cal"}
    key = np.array([r["options"].index(r["target"]) for r in rows])
    q = predictions("qwen.jsonl")
    assert {r["id"] for r in rows} == q.keys()
    qwen = np.array([q[r["id"]] for r in rows])
    with np.load("specialist.npz") as f:
        assert list(f["ids"]) == [r["id"] for r in rows]
        auto_scores = {k: f[k] for k in f if k != "ids"}
    spec = (auto_scores["dino"] + auto_scores["siglip"]) / 2
    # Historical calibration has the same reader protocols as live selection.
    donor = reader_counts(rows, "yoked")
    target = reader_counts(rows, "scrambled40")
    latest = np.array([r["last"] for r in rows])
    repeated = np.array([r["condition"] == "repeated" for r in rows])
    x = np.column_stack(
        [features(m, key) for m in [qwen, *auto_scores.values()]] + [latest, repeated, latest * repeated]
    )
    x = (x - x[cal].mean(0)) / x[cal].std(0)
    x = np.column_stack([np.ones(len(x)), x])
    b = fit(x[cal], target[cal], np.ones(cal.sum()))
    auto = (x @ b)[~cal]
    # Exact marginalization over possible single taps, sampled uniformly from
    # the released donor judgments, independently for each candidate.
    plus = [np.column_stack([x, np.full(len(x), flag)]) for flag in [0, 1]]
    w = fit(np.vstack([m[cal] for m in plus]), np.tile(target[cal], 2), np.r_[1 - donor[cal], donor[cal]])
    signals = [(p @ w)[~cal] for p in plus]
    dt = donor[~cal]
    ps = [1 - dt, dt]
    fusion_one = np.zeros(len(test) // 2)
    fusion_two = fusion_one.copy()
    for sig, p in zip(signals, ps):
        fusion_one += 0.5 * p[::2] * choose(sig[::2], auto[1::2])
        fusion_one += 0.5 * p[1::2] * choose(auto[::2], sig[1::2])
        for t, pt in zip(signals, ps):
            fusion_two += p[::2] * pt[1::2] * choose(sig[::2], t[1::2])
    pol = dict(
        random=np.full(len(test) // 2, 0.5),
        earlier=np.zeros(len(test) // 2),
        later=np.ones(len(test) // 2),
        qwen=decision(features(qwen, key)[~cal, 0]),
        specialist=decision(features(spec, key)[~cal, 0]),
        auto=decision(auto),
        human_two_taps=0.5 + 0.5 * (dt[1::2] - dt[::2]),
        auto_one_tap=fusion_one,
        auto_two_taps=fusion_two,
    )
    # Independently permute donor signals within target and early/late status,
    # averaging all permutations to leave concept-specific difficulty intact.
    groups = [(r["target"], r["last"], r["condition"]) for r in test]
    means = {g: np.mean([v for i, v in enumerate(dt) if groups[i] == g]) for g in set(groups)}
    sham = np.array([means[g] for g in groups])
    pol["auto_shuffled_taps"] = sum(
        p[::2] * t[1::2] * choose(s[::2], u[1::2])
        for s, p in zip(signals, [1 - sham, sham])
        for u, t in zip(signals, [1 - sham, sham])
    )
    xall = np.column_stack([x, donor])
    wall = fit(xall[cal], target[cal], np.ones(cal.sum()))
    pol["auto_all_taps"] = decision((xall @ wall)[~cal])
    models = {"qwen": (qwen.argmax(1) == key)[~cal], "specialist": (spec.argmax(1) == key)[~cal]}
    # Brier score against individual test clicks with equal weight per drawing.
    item, artist, reader, ok, _, _, counts = trials(test)
    zero_loss = (ok - expit(auto[item])) ** 2
    tap_loss = sum(p[item] * (ok - expit(sig[item])) ** 2 for p, sig in zip(ps, signals))
    weights = 1.0 / counts
    delta = clustered_bootstrap(artist, reader, (tap_loss - zero_loss) * weights, weights)
    brier_result = dict(
        auto=np.average(zero_loss, weights=weights),
        plus_tap=np.average(tap_loss, weights=weights),
        delta_interval=np.percentile(delta, [2.5, 97.5]).tolist(),
    )
    sizes = {}
    for split in ("cal", "test"):
        rr = [r for r in rows if r["split"] == split]
        sizes[split] = dict(
            pairs=len(rr) // 2,
            artists=len({r["author"] for r in rr}),
            targets=len({r["target"] for r in rr}),
            **{
                k: dict(
                    clicks=sum(len(r[k]) for r in rr), sessions=len({v["reader"] for r in rr for v in r[k]})
                )
                for k in ("yoked", "scrambled40")
            },
        )
    res = dict(
        counts=sizes,
        selector=utility(test, pol),
        known_key=key_check(test, models, dt, auto),
        forecast_brier=brier_result,
        gui=gui(),
    )
    print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
