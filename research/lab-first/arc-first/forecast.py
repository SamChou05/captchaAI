"""Forecast an independent human cohort's level-one action budget from short probes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from horizons import contrast, read

DRAWS = 128
RESERVED = {
    "llm/direct/anthropic-claude-opus-5-high",
    "llm/direct/openai-gpt-5-6-sol-max",
    "llm/direct/openai-gpt-6-astra-max",
}


def effort(r):
    level = r["level1"]
    return level["actions"] if level["completed"] else np.inf


def upper_median(values):
    v = sorted(x for x in values if np.isfinite(x))
    return float(v[len(v) // 2]) if v else np.nan


def outcomes(group):
    counts = np.array([effort(r) for r in group])
    return [np.log1p(upper_median(counts)), np.mean(counts <= 16)]


def inputs(r):
    return r.get("observed", r["actions"])


def agree(a, b):
    if not a or not b or a[0] != b[0]:
        return False
    return a[0] != 6 or np.hypot(a[1] - b[1], a[2] - b[2]) <= 6.4


def opener(group, reference):
    actions = [inputs(r)[0] if inputs(r) else [] for r in group]
    spatial = [a for a in actions if a and a[0] == 6]
    directional = sum(1 for a in actions if a and a[0] in (1, 2, 3, 4))
    distance = (
        np.mean([np.hypot(a[1] - 31.5, a[2] - 31.5) / 64 for a in spatial])
        if spatial
        else 0.0
    )
    matches = [
        agree(a, inputs(s)[0])
        for a, r in zip(actions, group)
        for s in reference
        if r is not s and inputs(s)
    ]
    return [
        len(spatial) / len(group),
        directional / len(group),
        distance,
        np.mean(matches) if matches else 0.0,
    ]


def baseline(agents):
    counts = np.array([effort(r) for r in agents])
    best = counts.min()
    return [
        *outcomes(agents),
        np.log1p(best) if np.isfinite(best) else np.nan,
        np.isfinite(counts).mean(),
        *opener(agents, agents),
    ]


def prefix_features(group, k):
    rows = []
    for r in group:
        n = effort(r)
        end = int(min(k, n))
        seq = inputs(r)[:end]
        rows.append(
            [len(set(map(tuple, seq))) / max(1, len(seq)), n <= k, np.log1p(end)]
        )
    return list(np.mean(rows, axis=0))


def probe_arms(base, agents, group):
    opening = base + opener(group, agents)
    arms = {"one": opening}
    for k in (3, 8, 16):
        arms[f"prefix{k}"] = opening + prefix_features(group, k)
    arms["full"] = (
        opening + outcomes(group) + [np.mean([np.isfinite(effort(r)) for r in group])]
    )
    if all("times_s" in r for r in group):
        times = [
            r["times_s"][0]
            for r in group
            if r["times_s"] and r["times_s"][0] is not None and r["times_s"][0] >= 0
        ]
        arms["timed_one"] = opening + [np.log1p(times).mean() if times else np.nan]
    return arms


def design(original, records, cohort, equal):
    games = sorted({r["game"] for r in original})
    xx, yy = [], []
    # Independent random streams preserve outcome splits across analyses.
    rng = np.random.default_rng(607)
    alternate = np.random.default_rng(608)
    pseudo = np.random.default_rng(609)
    for game in games:
        orig = [r for r in original if r["game"] == game]
        other = [r for r in records if r["game"] == game and r["human"]]
        models = [r for r in records if r["game"] == game and not r["human"]]
        reserved = [r for r in models if r["actor"] in RESERVED]
        if equal:
            models = [r for r in models if r["actor"] not in RESERVED]
        assert len(orig) > 3 and len(other) >= 3 and len(reserved) == 3
        base = baseline(models)
        for _ in range(DRAWS):
            order = rng.permutation(len(orig))
            donors = (
                [orig[i] for i in order[:3]]
                if cohort == "original"
                else [other[i] for i in alternate.choice(len(other), 3, replace=False)]
            )
            y = outcomes([orig[i] for i in order[3:]])
            arms = {"mean": [], "auto": base}
            for tag, g in [
                ("human", donors),
                ("agent", [reserved[i] for i in pseudo.permutation(3)]),
            ]:
                if tag == "agent" and not equal:
                    continue
                for n in (1, 3):
                    extra = probe_arms(base, models, g[:n])
                    for horizon, value in extra.items():
                        if equal and horizon != "one":
                            continue
                        arms[f"{tag}{n}_{horizon}"] = value
            xx.append(arms)
            yy.append(y)
    return games, {k: np.array([r[k] for r in xx]) for k in xx[0]}, np.array(yy)


def predict(x, y, fold):
    pred = np.empty_like(y)
    for g in np.unique(fold):
        test = fold == g
        for j in range(y.shape[1]):
            train = ~test & np.isfinite(y[:, j])
            mu = y[train, j].mean()
            if x.shape[1] == 0:
                pred[test, j] = mu
                continue
            t = x[train]
            xm = np.nansum(t, axis=0) / np.maximum(1, np.isfinite(t).sum(axis=0))
            z = np.nan_to_num(x - xm)
            sd = z[train].std(axis=0)
            z /= np.where(sd > 1e-9, sd, 1.0)
            mat = z[train]
            coef = np.linalg.solve(
                mat.T @ mat + 0.5 * len(mat) * np.eye(mat.shape[1]),
                mat.T @ (y[train, j] - mu),
            )
            pred[test, j] = mu + z[test] @ coef
    return pred


def losses(pred, truth):
    p = np.column_stack((np.maximum(pred[:, 0], 0), np.clip(pred[:, 1], 0, 1)))
    err = np.column_stack(
        (
            np.abs(p[:, 0] - truth[:, 0]),
            np.abs(np.expm1(p[:, 0]) - np.expm1(truth[:, 0])),
            np.abs(p[:, 1] - truth[:, 1]),
        )
    )
    return np.nanmean(err.reshape(-1, DRAWS, 3), axis=1)


def run(original, records, cohort, equal):
    games, xx, y = design(original, records, cohort, equal)
    assert len(games) > 1 and set(games) <= {r["game"] for r in records}
    fold = np.repeat(np.arange(len(games)), DRAWS)
    errs = {k: losses(predict(x, y, fold), y) for k, x in xx.items()}
    errs["raw_agents"] = losses(xx["auto"][:, :2], y)
    draws = np.random.default_rng(4516).integers(len(games), size=(5000, len(games)))
    changes = {}
    for name, value in errs.items():
        if not name.startswith("human"):
            continue
        refs = ["auto", "raw_agents"]
        if equal:
            refs.append(name.replace("human", "agent"))
        for ref in refs:
            delta = value - errs[ref]
            changes[name + " minus " + ref] = contrast(delta, draws)
    return {
        "missing_median_targets": int(np.isnan(y[:, 0]).sum()),
        "mae": {k: v.mean(axis=0).tolist() for k, v in errs.items()},
        "error_change_95ci": changes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "original",
        type=Path,
        nargs="+",
        help="File(s) of anonymous numeric first-stage ARC Prize human sessions",
    )
    args = p.parse_args()
    runs = [
        json.loads(line)
        for filename in args.original
        for line in filename.read_text().splitlines()
    ]
    if any(not r.get("times_s") or r["times_s"][0] is None for r in runs):
        for r in runs:
            r.pop("times_s", None)
    traces = read(HERE / "prefixes.jsonl.gz")
    out = {
        "games": sorted({r["game"] for r in runs}),
        "metrics": [
            "log1p_upper_median_actions",
            "upper_median_actions",
            "fraction_solved_by_16",
        ],
        "original_runs": len(runs),
        "splits_per_game": DRAWS,
    }
    for tag, cohort, equal in [
        ("primary", "original", False),
        ("equal_budget", "original", True),
        ("other_human_cohort", "think_aloud", False),
    ]:
        out[tag] = run(runs, traces, cohort, equal)
    print(json.dumps(out, indent=2, allow_nan=False))
