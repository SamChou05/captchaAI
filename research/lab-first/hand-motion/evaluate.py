"""Compare frame localization and early/late judgments on source-held-out clips."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def scores(task, keys):
    rows = list(map(json.loads, Path(task + ".jsonl").read_text().splitlines()))
    by_id = {r["key"]: r for r in rows}
    assert len(rows) == len(by_id) == len(keys) and set(by_id) == set(keys)
    probs = np.array([by_id[k]["probs"] for k in keys])
    assert np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1))
    if task != "state":
        assert np.allclose(probs.sum(axis=1), 1)
    return probs


def inputs():
    rows = read_csv("manifest.csv")
    keys = [r["key"] for r in rows]
    y = np.array([int(r["answer"]) for r in rows])
    video = np.array([r["video"] for r in rows])
    test = np.array([r["arm"] == "test" for r in rows])
    assert (
        test.sum() == 97
        and len(set(video[test])) == 33
        and len(set(video[~test])) == 108
    )
    assert set(video[test]).isdisjoint(video[~test])
    assert len({r["sha256"] for r in rows}) == 141
    release = np.array([r["action"] == "release" for r in rows])
    reader = {r["key"]: int(r["frame"]) for r in read_csv("reader.csv")}
    assert len(reader) == len(rows)
    codex = np.array([reader[k] for k in keys])
    exact = scores("exact", keys)
    binary = scores("binary", keys)[:, 1]
    state = scores("state", keys)
    # Fit a step change in contact probability. Before a release, expect
    # contact; after a release, expect separation. Invert for a contact.
    after = np.where(release[:, None], 1 - state, state)
    step = np.array(
        [after[:, k:].mean(1) - after[:, :k].mean(1) for k in range(1, 10)]
    ).T
    jump = np.diff(after, axis=1)
    state_frame = step.argmax(1) + 1
    with np.load("flow.npz") as flow:
        assert list(flow["keys"]) == keys
        change = flow["change"]
        motion = flow["flow"]
    flow_frame = change.argmax(1) + 1
    frame = {
        "middle4": np.full(len(rows), 4),
        "middle5": np.full(len(rows), 5),
        "qwen": exact.argmax(1),
        "codex": codex,
        "motion_peak": flow_frame,
        "state_step": state_frame,
        "state_jump": jump.argmax(1) + 1,
    }
    pred = {k: (v >= 5).astype(float) for k, v in frame.items()}
    pred.update(qwen_direct=binary, qwen_mass=exact[:, 5:].sum(1))
    # Once the post-event state is visible in frame 4, the event is early.
    pred["state_middle_only"] = 1 - after[:, 4]
    pred["state_relative_middle"] = (
        after[:, 4] < (after[:, 0] + after[:, 9]) / 2
    ).astype(float)
    # Collapsing each motion channel to first-half vs second-half activity
    # keeps the feature dimension small for the limited label budgets.
    relative = (motion[:, 5:].mean(1) - motion[:, :4].mean(1)) / (motion.mean(1) + 1e-6)
    movement = np.column_stack([release, flow_frame, relative])
    qwen = np.column_stack(
        [
            release,
            binary,
            pred["qwen_mass"],
            state_frame,
            frame["state_jump"],
            step[:, 4:].max(1) - step[:, :4].max(1),
        ]
    )
    local = np.column_stack([movement, qwen[:, 1:]])
    all_features = np.column_stack([local, codex])
    x = {
        "motion": movement,
        "local": local,
        "full": all_features,
        "calibrate_reader": np.column_stack([release, codex]),
    }
    return rows, video, y, release, test, frame, pred, x


def ci(values, video):
    _, groups = np.unique(video, return_inverse=True)
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=values)
    draw = np.random.default_rng(81).integers(len(sizes), size=(5000, len(sizes)))
    means = sums[draw].sum(1) / sizes[draw].sum(1)
    return [float(values.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def fit(x, labels, train, test):
    scaler = StandardScaler().fit(x[train])
    return (
        Ridge(alpha=10)
        .fit(scaler.transform(x[train]), labels)
        .predict(scaler.transform(x[test]))
    )


def draws(y, release, test, n):
    rng = np.random.default_rng(911)
    for _ in range(200):
        draw = rng.choice(np.flatnonzero(~test), size=n, replace=False)
        label = y[draw]
        shuffled = label.copy()
        for action in [True, False]:
            sel = release[draw] == action
            shuffled[sel] = rng.permutation(label[sel])
        yield draw, label, shuffled


def transfer(video, y, release, test, pred, x, n):
    teachers = [
        "human",
        "shuffled",
        "codex",
        "qwen_direct",
        "qwen_mass",
        "state_step",
        "motion_peak",
    ]
    scores = {k: [] for k in teachers}
    scores.update({k: [] for k in x if k != "full"})
    for draw, label, shuffled in draws(y, release, test, n):
        train_labels = np.column_stack(
            [label, shuffled, *(pred[k][draw] for k in teachers[2:])]
        )
        out = fit(x["full"], train_labels, draw, test)
        for i, name in enumerate(teachers):
            scores[name].append((out[:, i] >= 0.5) == y[test])
        for name, features in x.items():
            if name != "full":
                scores[name].append(
                    (fit(features, label, draw, test) >= 0.5) == y[test]
                )
    means = {name: np.mean(s, axis=0) for name, s in scores.items()}
    direct = {f"direct_{k}": ((v[test] >= 0.5) == y[test]) for k, v in pred.items()}
    baseline = direct["direct_codex"]
    return {
        "accuracy": {k: float(v.mean()) for k, v in means.items()},
        "human_minus": {
            k: ci(means["human"] - v, video[test])
            for k, v in {**means, **direct}.items()
            if k != "human"
        },
        "vs_reader_fixed": float(((1 - baseline) * means["human"]).sum()),
        "vs_reader_broken": float((baseline * (1 - means["human"])).sum()),
        "local_minus_reader": ci(means["local"] - baseline, video[test]),
        "calibration_minus_reader": ci(
            means["calibrate_reader"] - baseline, video[test]
        ),
    }


def timing(video, y, release, test, frame, x):
    """Fit frame regressions with 64 frame labels or their binary reductions."""
    names = [
        "human_frame",
        "human_bit",
        "codex_frame",
        "qwen_frame",
        "shuffled",
        "calibrate_reader",
    ]
    guesses = {name: [] for name in names}
    for draw, label, shuffled in draws(y, release, test, 64):
        annotations = np.column_stack(
            [
                label,
                np.where(label >= 5, 7, 2),
                frame["codex"][draw],
                frame["qwen"][draw],
                shuffled,
            ]
        )
        out = fit(x["full"], annotations, draw, test)
        calibrated = fit(x["calibrate_reader"], label, draw, test)
        for i, column in enumerate(np.column_stack([out, calibrated]).T):
            guesses[names[i]].append(np.rint(column).clip(0, 9))
    guesses["codex_direct"] = [frame["codex"][test]]
    guesses["codex_midpoint"] = [np.rint(0.5 * frame["codex"][test] + 0.5 * 4.5)]
    result = {}
    for metric, tolerance in [("exact", 0), ("within_one", 1)]:
        hit = {
            k: (np.abs(np.asarray(v) - y[test]) <= tolerance).mean(0)
            for k, v in guesses.items()
        }
        result[metric] = {
            "accuracy": {k: float(v.mean()) for k, v in hit.items()},
            "frame_minus": {
                k: ci(hit["human_frame"] - v, video[test])
                for k, v in hit.items()
                if k != "human_frame"
            },
            "bit_minus_midpoint": ci(
                hit["human_bit"] - hit["codex_midpoint"], video[test]
            ),
        }
    return result


def threshold_budget(video, y, release, test, frame, pred):
    """Learn a single integer cutoff for 'late' in the reader's release estimates."""
    fit_pool = np.flatnonzero(release & ~test)
    held = release & test
    labels = {
        "human": y,
        "qwen_mass": pred["qwen_mass"],
        "state_jump": pred["state_jump"],
    }
    thresholds = np.array([5, 4, 6, 3, 7, 2, 8, 1, 9])  # favor the default on ties
    rules = frame["codex"][:, None] >= thresholds
    direct = rules[held, 0] == y[held]
    report = {}
    for n in [4, 16, 64]:
        rng = np.random.default_rng(104)
        scores = {k: [] for k in labels}
        for _ in range(200):
            draw = rng.choice(fit_pool, n, replace=False)
            for key, label in labels.items():
                loss = ((rules[draw] - label[draw, None]) ** 2).mean(0)
                best = int(np.argmin(loss))
                scores[key].append(rules[held, best] == y[held])
        means = {k: np.mean(v, axis=0) for k, v in scores.items()}
        report[n] = {
            "accuracy": {k: float(v.mean()) for k, v in means.items()},
            "vs_direct": ci(means["human"] - direct, video[held]),
            "vs_state": ci(means["human"] - means["state_jump"], video[held]),
        }
    return report


def main():
    rows, video, y, release, test, frame, pred, x = inputs()
    late = (y >= 5).astype(int)
    test_rows = [r for r in rows if r["arm"] == "test"]
    crowd = [int(r["answer"]) - int(r["crowd"]) for r in test_rows if r["crowd"]]
    report = {
        "key_audit": {
            "single_same_type": len(crowd),
            "same_frame": crowd.count(0),
            "within_one": sum(abs(err) <= 1 for err in crowd),
        }
    }
    consistent = np.array([r["agent"] == "hand-object" for r in rows])
    for arm, subset in {
        "test": test,
        "release": test & release,
        "contact": test & ~release,
        "matching_crowd_hand": test & consistent,
        "train": ~test,
    }.items():
        fs = {}
        for name, guess in frame.items():
            error = guess[subset] - y[subset]
            fs[name] = {
                "exact": float((error == 0).mean()),
                "within_one": float((abs(error) <= 1).mean()),
                "mae": float(abs(error).mean()),
                "bias": float(error.mean()),
            }
        bs = {
            k: float(((v[subset] >= 0.5) == late[subset]).mean())
            for k, v in pred.items()
        }
        report[arm] = {"n": int(subset.sum()), "frame": fs, "half": bs}
    report["transfer"] = {
        n: transfer(video, late, release, test, pred, x, n) for n in [16, 64]
    }
    report["timing"] = timing(video, y, release, test, frame, x)
    report["release_transfer"] = transfer(
        video[release],
        late[release],
        release[release],
        test[release],
        {k: v[release] for k, v in pred.items()},
        {k: v[release] for k, v in x.items()},
        64,
    )
    # Post hoc check for a simple time-index convention learned from train only.
    thresholds = np.arange(1, 10)
    train_release = release & ~test
    test_release = release & test
    rule = frame["codex"][:, None] >= thresholds
    fit_acc = (rule[train_release] == late[train_release, None]).mean(0)
    best = int(fit_acc.argmax())
    report["release_threshold"] = {
        "late_from": int(thresholds[best]),
        "train_accuracy": float(fit_acc[best]),
        "n": int(test_release.sum()),
        "correct": int((rule[test_release, best] == late[test_release]).sum()),
    }
    report["threshold_budget"] = threshold_budget(
        video, late, release, test, frame, pred
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
