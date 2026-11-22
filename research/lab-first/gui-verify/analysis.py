"""Run offline from the extracted public data and recorded model reads."""

import csv
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.special import expit

RAW = Path("raw")
OUT = Path("results")
SEEDS = 16
REPLICATES = 5000


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stable_hash(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def ms_data():
    rows = load(RAW / "microsoft.jsonl")
    tasks = json.loads(Path("private/order.json").read_text())
    screens = list(csv.reader(Path("private/screenshot.csv").read_text().splitlines()))
    answers = Path("private/answer.csv").read_text().splitlines()
    assert len(set(tasks)) == len(answers) == len(screens) == 48
    assert (
        tasks
        == sorted(
            [r["task_id"] for r in rows],
            key=lambda t: stable_hash("final-only/18031/" + t),
        )[:48]
    )
    for r in rows:
        r["group"] = r["task_id"].split("--")[0].lower()
        r["raw"] = {
            "uv": r["uv_outcome_success"],
            "multimodal": r["mm_is_success"],
            "legacy": r["verifier_is_success"],
            "rubric": r["uv_rubric_score"],
        }
        native = r["gpt_score"]
        r["features"] = [
            1,
            *[2 * v - 1 for v in r["raw"].values()],
            0 if native < 0 else 2 * native - 1,
            int(native < 0),
            np.log(r["n_screenshots"] / 10),
        ]
        if r["task_id"] in tasks:
            i = tasks.index(r["task_id"])
            prob, cat = screens[i]
            r.update(
                screen=int(prob) / 100,
                answer=int(answers[i]) / 100,
                category=cat,
                exposed=r["group"] in ("4shared", "adoptapet") or i in (5, 14),
            )
            assert (
                cat in ("P", "F", "U")
                and 0 <= r["screen"] <= 1
                and 0 <= r["answer"] <= 1
            )
    assert len(rows) == 106 and sum(len(r["people"]) for r in rows) == 215
    return rows


def mc_data():
    rows = []
    label = {"Unsuccessful": 0, "Successful": 1}
    for r in load(RAW / "mcgill_dual.jsonl"):
        if any(p["outcome"] not in label for p in r["people"]):
            continue
        people = [
            dict(worker=p["worker"], label=label[p["outcome"]]) for p in r["people"]
        ]
        assert len(people) == len(set(p["worker"] for p in people)) == 2
        signals = {
            "state": r["state"],
            "claude": r["claude-3.7-sonnet-noaxtree"],
            "gpt4o": r["gpt-4o-noaxtree"],
        }
        assert all(v in (0, 1) for v in signals.values())
        features = [1, *[2 * v - 1 for v in signals.values()]]
        signals["majority"] = int(sum(signals.values()) >= 2)
        rows.append(
            dict(
                people=people,
                group=r["task"],
                task_id=r["model"] + "/" + r["task"],
                features=features,
                raw=signals,
            )
        )
    assert len(rows) == 105
    return rows


def fit(x, y, weight):
    # Ridge logistic regression with intercept excluded from penalty.
    b = np.zeros(x.shape[1])
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    for _ in range(50):
        p = expit(x @ b)
        gradient = x.T @ (weight * (p - y)) + penalty @ b
        if max(abs(gradient)) < 1e-8:
            return b
        hessian = x.T @ ((weight * p * (1 - p))[:, None] * x) + penalty
        b -= np.linalg.solve(hessian, gradient)
    raise RuntimeError("Newton iteration failed to converge")


def predictions(rows, base, mode="all"):
    folds = np.array([stable_hash("site/18031/" + r["group"]) % 5 for r in rows])
    x = np.array([r["features"] for r in rows])
    for key in {"all": [], "screen": ["screen"], "rich": ["screen", "answer"]}[mode]:
        x = np.column_stack((x, [2 * r[key] - 1 for r in rows]))
    outputs = []
    for worker in sorted({p["worker"] for r in rows for p in r["people"]}):
        for fold in range(5):
            test = [
                i
                for i, r in enumerate(rows)
                if folds[i] == fold and any(p["worker"] == worker for p in r["people"])
            ]
            if not test:
                continue
            train = np.where(folds != fold)[0]
            eligible = {
                i: [p for p in rows[i]["people"] if p["worker"] != worker]
                for i in train
            }
            assert all(eligible.values())
            # On new tasks, train using precisely one label per source item in each draw.
            learned = {}
            pseudo = [rows[i]["raw"][base] for i in train]
            weight = np.ones(len(train))
            learned["pseudo"] = fit(x[train], pseudo, weight)
            if all("screen" in r for r in rows):
                for read in ("screen", "answer"):
                    teacher = np.array([rows[i][read] for i in train])
                    learned["soft_" + read] = fit(x[train], teacher, weight)
                    learned["binary_" + read] = fit(x[train], teacher >= 0.5, weight)
            for seed in range(SEEDS):
                y = [
                    min(
                        eligible[i],
                        key=lambda p: stable_hash(
                            str(seed) + "/" + rows[i]["task_id"] + "/" + p["worker"]
                        ),
                    )["label"]
                    for i in train
                ]
                learned["one_" + str(seed)] = fit(x[train], y, weight)

            # To learn the value of buying one verdict on the test item, hold out
            # the target reviewer from both roles throughout the paired training.
            pairs = []
            for i in train:
                people = eligible[i]
                for target, peer in permutations(people, 2):
                    pairs.append(
                        (
                            i,
                            target["label"],
                            2 * peer["label"] - 1,
                            1 / (len(people) * (len(people) - 1)),
                        )
                    )
            idx, y, probes, w = map(np.array, zip(*pairs))
            learned["auto"] = fit(x[idx], y, w)
            augmented = fit(np.column_stack((x[idx], probes)), y, w)
            # All available training labels in an automatic baseline is a sensitivity
            # for restriction to items still having 2 workers after exclusion.
            learned["auto_all"] = fit(
                x[train],
                [np.mean([p["label"] for p in eligible[i]]) for i in train],
                weight,
            )
            for i in test:
                r = rows[i]
                raw = dict(r["raw"])
                if mode != "all":
                    raw.update(screen=r["screen"], answer=r["answer"])
                for k, b in learned.items():
                    raw[k] = float(expit(x[i] @ b))
                for target, peer in permutations(r["people"], 2):
                    if target["worker"] != worker:
                        continue
                    p = float(expit(np.r_[x[i], 2 * peer["label"] - 1] @ augmented))
                    outputs.append(
                        dict(
                            i=i,
                            task=r["task_id"],
                            group=r["group"],
                            fold=fold,
                            worker=worker,
                            peer_worker=peer["worker"],
                            target=target["label"],
                            pred=dict(**raw, peer=peer["label"], aug=p),
                        )
                    )
    assert len(outputs) == sum(len(r["people"]) * (len(r["people"]) - 1) for r in rows)
    return outputs


def task_scores(rows, outputs):
    names = list(outputs[0]["pred"])
    probs = np.array([[o["pred"][k] for k in names] for o in outputs])
    y = np.array([o["target"] for o in outputs])[:, None]
    assert np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all()
    ids = np.array([o["i"] for o in outputs])
    scores = {}
    for metric, values in [("acc", (probs >= 0.5) == y), ("brier", (probs - y) ** 2)]:
        by_task = np.array([values[ids == i].mean(axis=0) for i in range(len(rows))])
        scores[metric] = {
            k: by_task[:, j] for j, k in enumerate(names) if not k.startswith("one_")
        }
        scores[metric]["one"] = by_task[
            :, [names.index("one_" + str(s)) for s in range(SEEDS)]
        ].mean(axis=1)
    return scores


def summarize(rows, scores, comparisons):
    groups = [r["group"] for r in rows]
    unique, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(18031)
    counts = rng.multinomial(
        len(unique), np.ones(len(unique)) / len(unique), size=REPLICATES
    )[:, inv]
    weights = counts / counts.sum(axis=1, keepdims=True)
    result = {"n": len(rows), "groups": len(unique), "methods": {}, "differences": {}}
    for metric, methods in scores.items():
        for k, v in methods.items():
            result["methods"].setdefault(k, {})[metric] = float(v.mean())
        for new, old in comparisons:
            v = (methods[new] - methods[old]) * (1 if metric == "acc" else -1)
            result["differences"].setdefault(new + " vs " + old, {})[metric] = [
                v.mean(),
                *np.percentile(weights @ v, [2.5, 97.5]),
            ]
    return result


def diagnostics(rows, base):
    unanimous = [r for r in rows if len({p["label"] for p in r["people"]}) == 1]

    def truth(r):
        return r["people"][0]["label"]

    result = {
        "unanimous": len(unanimous),
        "unanimous_pass": sum(map(truth, unanimous)),
        "checks": {},
    }
    keys = list(rows[0]["raw"])
    short = all("screen" in r for r in rows)
    if short:
        keys += ["screen", "answer"]
    for k in keys:

        def pred(r):
            return int((r[k] if k in ("screen", "answer") else r["raw"][k]) >= 0.5)

        result["checks"][k] = dict(
            fn=sum(pred(r) < truth(r) for r in unanimous),
            fp=sum(pred(r) > truth(r) for r in unanimous),
            fixed=sum(
                pred(r) == truth(r) and r["raw"][base] != truth(r) for r in unanimous
            ),
            spoiled=sum(
                pred(r) != truth(r) and r["raw"][base] == truth(r) for r in unanimous
            ),
        )
    if base == "state":
        result["unanimous_all_machines_wrong"] = sum(
            all(v != truth(r) for v in r["raw"].values()) for r in unanimous
        )
    if base == "uv":
        result["adjudicated_agreement"] = np.mean(
            [r["raw"]["uv"] == r["final_human_outcome_label"] for r in rows]
        )
        result["n_screenshots_quantiles"] = np.percentile(
            [r["n_screenshots"] for r in rows], [0, 25, 50, 75, 100]
        ).tolist()
        result["unanimous_vs_adjudicated_conflicts"] = sum(
            truth(r) != r["final_human_outcome_label"] for r in unanimous
        )
    if short:
        result["all_3_wrong"] = [
            r["task_id"]
            for r in unanimous
            if all(
                int(v >= 0.5) != truth(r)
                for v in [r["screen"], r["answer"], r["raw"]["uv"]]
            )
        ]
    return result


def run(name, rows, base, mode="all"):
    outputs = predictions(rows, base, mode)
    (OUT / (name + ".jsonl")).write_text("".join(json.dumps(o) + "\n" for o in outputs))
    scores = task_scores(rows, outputs)
    comparisons = [
        ("aug", "auto"),
        ("aug", "auto_all"),
        ("one", "pseudo"),
        ("one", base),
        ("peer", base),
        ("peer", "auto"),
    ]
    if mode != "all":
        comparisons.extend(
            [
                ("answer", "screen"),
                ("peer", "answer"),
                ("one", "answer"),
                ("aug", "answer"),
                ("peer", "screen"),
            ]
        )
    if base == "state":
        comparisons.extend([("one", "majority"), ("aug", "majority")])
    if all("screen" in r for r in rows):
        for read in ("screen", "answer"):
            comparisons.extend([("one", "soft_" + read), ("one", "binary_" + read)])
    result = summarize(rows, scores, comparisons)
    result["audit"] = diagnostics(rows, base)
    if base == "uv":
        # Evaluate the same predictions under the lab's final scoring standard.
        # It incorporates reviewer judgments, so is not an independent target.
        rescore = [
            dict(o, target=rows[o["i"]]["final_human_outcome_label"]) for o in outputs
        ]
        result["adjudicated"] = summarize(rows, task_scores(rows, rescore), comparisons)
    if name == "rich":
        for k, cats in [("conclusive", "PF"), ("insufficient", "U")]:
            indices = [i for i, r in enumerate(rows) if r["category"] in cats]
            subset = [rows[i] for i in indices]
            sub_scores = {
                metric: {k: v[indices] for k, v in methods.items()}
                for metric, methods in scores.items()
            }
            result[k] = summarize(subset, sub_scores, comparisons)
            result[k]["audit"] = diagnostics(subset, base)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    rows = ms_data()
    sub = [r for r in rows if "screen" in r]
    result = {
        "microsoft": run("microsoft", rows, "uv"),
        "matched": run("matched", sub, "uv"),
        "screen": run("screen", sub, "uv", "screen"),
        "rich": run("rich", sub, "uv", "rich"),
        "sensitivity": run(
            "sensitivity", [r for r in sub if not r["exposed"]], "uv", "rich"
        ),
        "mcgill": run("mcgill", mc_data(), "state"),
    }
    # Difference in the marginal benefit of the reviewer on the identical 48 runs.
    contrasts = {"acc": {}, "brier": {}}
    for name in ("matched", "screen", "rich"):
        scores = task_scores(sub, load(OUT / (name + ".jsonl")))
        for key in contrasts:
            contrasts[key][name] = scores[key]["aug"] - scores[key]["auto"]
    result["interaction"] = summarize(
        sub, contrasts, [("screen", "matched"), ("rich", "matched")]
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, r in result.items():
        print(name, r["n"], {k: round(v["acc"], 3) for k, v in r["methods"].items()})


if __name__ == "__main__":
    main()
