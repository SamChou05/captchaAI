"""Exploratory analyses chosen after the elevated line baseline results."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from analyze import bootstrap, count, evaluate, observations, source_yaws, wrap


def by_gap(rows, methods):
    blocks = {}
    for gap in ["10", "30", "90"]:
        found = [r for r in rows if r["condition"] == gap]
        metrics = {}
        for method in methods:
            score = evaluate(found, method)
            metrics[method] = {
                k: score[k]
                for k in ["correct", "n", "ci", "mean_error", "agree_subset"]
            }
        blocks[gap] = {"sample": count(found), "methods": metrics}
    return blocks


def review(rows):
    # Workload is defined by automated disagreement before any references.
    answer = {}
    for gap in ["10", "30", "90", "natural"]:
        eligible = [
            r for r in rows if r["condition"] == gap and "v2_mode" in r["predictions"]
        ]
        if not eligible:
            continue
        disagree = [
            r
            for r in eligible
            if r["predictions"]["lines"] != r["predictions"]["v2_mode"]
        ]
        group = {}
        for label, items in [("all", eligible), ("review", disagree)]:
            if not items:
                continue
            model_errors, proxy_errors, best_errors = [], [], []
            model_correct = 0
            for r in items:
                model = r["predictions"]["majority"]
                proxy = r["calibrated_key"]
                model_correct += model == r["key"]
                model_errors.append(abs(r["yaw"][model]))
                proxy_errors.append(abs(r["yaw"][proxy]))
                best_errors.append(min(abs(a) for a in r["yaw"]))
            gain = np.subtract(model_errors, proxy_errors)
            group[label] = dict(
                **count(items),
                majority_correct=model_correct,
                mean_best_error_deg=round(np.mean(best_errors), 3),
                mean_majority_error_deg=round(np.mean(model_errors), 3),
                mean_proxy_error_deg=round(np.mean(proxy_errors), 3),
                mean_proxy_gain_deg=round(gain.mean(), 3),
                proxy_gain_ci=bootstrap(gain, [r["id"] for r in items]),
            )
        answer[gap] = group
    return answer


def add_opposite(data, proposals, pairs):
    # The lab knows which proposals are the near-facing pair. V2 can first
    # choose the side by front mass, then use the pair vote for precision.
    _, reference, _ = source_yaws(data)
    rng = np.random.default_rng(214)
    near = {r["id"]: r for r in pairs if r["condition"] == "natural"}
    side = {
        r["id"]: r for r in map(json.loads, Path("side.jsonl").read_text().splitlines())
    }
    review = []
    rescued = []
    endangered = []
    recoverable = []
    errors = {
        name: []
        for name in [
            "pair_vote",
            "v2_front",
            "two_stage",
            "qwen_side",
            "cano_on_disagreement",
            "cano_proxy",
            "best",
        ]
    }
    both_sources = []
    counts = []
    for i, r in enumerate(proposals):
        code = r["id"]
        assert data["id"][i] == code
        first, geom = r["semantic"], r["geometric"]
        opposite = (geom + 18) % 36
        idx = rng.permutation(sorted({first, geom, opposite}))
        counts.append(len(idx))
        yaw = wrap(data["phase"][i] + idx * 10)
        chosen = first
        if code in near:
            item = near[code]
            chosen = item["views"][item["predictions"]["majority"]]
        pair = int(np.flatnonzero(idx == chosen)[0])
        scores = expit(data["logits"][i, idx].astype(float))
        assert np.isfinite(scores).all()
        front = scores[:, np.arange(-5, 6) % 360].sum(axis=1) / scores.sum(axis=1)
        v2 = int(front.argmax())
        proxy = int(abs(wrap(yaw - reference[i])).argmin())
        best = int(abs(yaw).argmin())
        stage = v2 if idx[v2] == opposite else pair
        assert side[code]["geometry"] == geom
        (near_a, far_b), (far_a, near_b) = side[code]["logprobs"]
        qwen = pair
        reviewed = pair
        if far_a + far_b > near_a + near_b:
            review.append(code)
            qwen = int(np.flatnonzero(idx == opposite)[0])
            if abs(wrap(yaw[qwen] - reference[i])) < 90:
                reviewed = qwen
            if abs(yaw[pair]) > 10 and abs(yaw[qwen]) <= 10:
                rescued.append(code)
            if abs(yaw[pair]) <= 10 and abs(yaw[qwen]) > 10:
                endangered.append(code)
        if idx[best] == opposite and abs(yaw[best]) <= 10:
            recoverable.append(code)
        both_sources.append(proxy == best)
        for name, k in {
            "pair_vote": pair,
            "v2_front": v2,
            "two_stage": stage,
            "qwen_side": qwen,
            "cano_on_disagreement": reviewed,
            "cano_proxy": proxy,
            "best": best,
        }.items():
            errors[name].append(abs(yaw[k]))
    agree = np.array(both_sources)
    oracle = np.array(errors["best"])
    distinct = np.array(counts) == 3
    ans = {}
    for name, seq in errors.items():
        distance = np.array(seq)
        correct = distance == oracle
        ans[name] = {
            "n": len(seq),
            "correct": int(correct.sum()),
            "ci": bootstrap(correct, data["id"]),
            "three_distinct": [int(correct[distinct].sum()), int(distinct.sum())],
            "agree_subset": [int(correct[agree].sum()), int(agree.sum())],
            "supported_recoverable": int(
                ((oracle <= 10) & (distance > 10) & agree).sum()
            ),
            "within10": int((distance <= 10).sum()),
            "mean_error": round(distance.mean(), 3),
            "oracle_gain_ci": bootstrap(distance - oracle, data["id"]),
        }
    ans["review_side"] = {
        "flagged": review,
        "available": recoverable,
        "corrected": rescued,
        "broken": endangered,
    }
    return ans


def main():
    data = dict(np.load("measurements.npz"))
    level = dict(data)
    level.update(dict(np.load("level.npz")))
    assert np.array_equal(level["id"], data["id"])
    level["logits"] = np.full_like(data["logits"], np.nan)
    geom = ["silhouette", "gray", "lines", "geometry_vote", "extra_ring"]
    results = {}
    results["eye_level"] = by_gap(observations(level)[0], geom)
    results["anchor_calibrated_cano"] = by_gap(
        observations(data, center_on_cano=True)[0], geom
    )
    for block in results["anchor_calibrated_cano"].values():
        sample = block["sample"]
        sample["oa_agrees"] = sample.pop("agree_calibrated")
        del sample["agree_raw"]
    rows, natural = observations(data)
    results["add_opposite"] = add_opposite(data, natural, rows)
    known = set(json.loads(Path("predecessor_overlap.json").read_text()))
    assert len(known) == 26
    unseen = [r for r in rows if r["id"] not in known]
    results["exclude_predecessor"] = by_gap(
        unseen, ["lines", "v2_mode", "v2_front", "majority"]
    )
    results["curation_proxy"] = review(rows)
    Path("sensitivity.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for condition in ["eye_level", "anchor_calibrated_cano", "exclude_predecessor"]:
        print(condition)
        for gap, block in results[condition].items():
            print(gap, {k: v["correct"] for k, v in block["methods"].items()})


if __name__ == "__main__":
    main()
