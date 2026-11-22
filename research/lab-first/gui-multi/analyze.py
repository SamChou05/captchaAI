"""Score fixed local model outputs against the public single and multiple click keys."""

import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from dataset import ARCHIVE, SEED, cohort, data, inside

RADIUS = 0.01 * math.sqrt(2)


def read(path):
    traces = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = (r["id"], r["mode"])
        assert key not in traces
        traces[key] = r["answer"]
    return traces


def soft(point, reference):
    # ActionEvaluator.smooth_coord_score from xlang-ai/OpenCUA
    if point is None or reference is None:
        return 0.0
    return math.exp(-120 * max(0.0, math.dist(point, reference) - RADIUS))


def task_interval(population, gains):
    """Task-clustered bootstrap. Unrun single-box cases have exactly zero gain."""
    tasks = sorted(set(r["task"] for r in population))
    counts = Counter(r["task"] for r in population)
    totals = Counter()
    for row in population:
        totals[row["task"]] += gains.get(row["id"], 0.0)
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(tasks), size=(5000, len(tasks)))
    numer = np.array([totals[t] for t in tasks])[index].sum(axis=1)
    denom = np.array([counts[t] for t in tasks])[index].sum(axis=1)
    return dict(
        gain_points=100 * sum(totals.values()) / len(population),
        task_bootstrap_ci95=(100 * np.quantile(numer / denom, [0.025, 0.975])).tolist(),
    )


def checks(rows, actor, qwen):
    counts = Counter()
    outcomes = []
    hard = {}
    smooth = {}
    point_error_gain = {}
    for r in rows:
        k = r["id"]
        pred = actor[k, "actor"]
        old = any(inside(pred, b) for b in r["orig"])
        new = old or any(inside(pred, b) for b in r["alt"])
        recovery = new and not old
        automatic = qwen[k, "propose"] if r["multi"] else None
        # Qwen gets one proposal. Generous control: expand that point to its entire
        # human box when it lands inside an additional accepted region.
        recovered_auto = not old and any(
            inside(pred, b) and inside(automatic, b) for b in r["alt"]
        )
        # Equal coordinate budget: add one point and use the benchmark's own
        # distance kernel, omitting the extra rectangle for both sources.
        initial = max(float(old), soft(pred, r["ref"]))
        human = soft(pred, r["alt_point"])
        machine = soft(pred, automatic) if r["alt"] else 0.0
        final = max(initial, float(new), human)
        if pred is not None and not old:
            verdict = actor[k, "verify"]
        else:
            verdict = "unused"
        counts.update(
            dict(
                n=1,
                parsed=pred is not None,
                anchor=inside(pred, r["anchor"]),
                original=old,
                expanded=new,
                added=recovery,
                added_disjoint=recovery and r["distinct"],
                added_covered_by_proposal=recovered_auto,
                initial_smooth=initial,
                final_smooth=final,
                smooth_added_human_point=max(initial, human) - initial,
                smooth_added_automatic_point=max(initial, machine) - initial,
                absolute_error_human_point=abs(max(initial, human) - final),
                absolute_error_automatic_point=abs(max(initial, machine) - final),
                added_with_human_point_radius=recovery and human == 1.0,
                added_with_model_point_radius=recovery and machine == 1.0,
                parsed_outside_original=pred is not None and not old,
                verifier_yes=verdict == "YES",
                verifier_yes_recovery=recovery and verdict == "YES",
                verifier_unsure=verdict == "UNSURE" or verdict is None,
            )
        )
        hard[k] = int(recovery)
        smooth[k] = final - initial
        point_error_gain[k] = abs(max(initial, machine) - final) - abs(
            max(initial, human) - final
        )
        if recovery:
            outcomes.append(
                dict(
                    id=k,
                    disjoint=r["distinct"],
                    verdict=verdict,
                    proposal_covers=recovered_auto,
                )
            )
    return dict(counts=counts, recoveries=outcomes), hard, smooth, point_error_gain


def discovery(rows, qwen, ref):
    out = Counter()
    gains = {}
    for r in rows:
        k = r["id"]
        point = qwen[k, "propose"]
        found = any(inside(point, b) for b in r["alt"])
        human = any(inside(r["alt_point"], b) for b in r["alt"])
        gains[k] = int(human) - int(found)
        out.update(
            dict(
                n=1,
                proposal_parsed=point is not None,
                proposal_in_alternative=found,
                human_coordinate_in_alternative=human,
            )
        )
        if r["distinct"]:
            verdict = ref[k, "reference"]
            out.update(
                dict(
                    disjoint_shown_yes=verdict == "YES",
                    disjoint_shown_no=verdict == "NO",
                    disjoint_shown_unsure=verdict == "UNSURE" or verdict is None,
                    disjoint_recognized_without_proposing=verdict == "YES"
                    and not found,
                )
            )
    return dict(counts=out, point_membership_difference=task_interval(rows, gains))


def rating_report(rows, actor, ratings, control_weight=1):
    samples = []
    for row in rows:
        k = row["id"]
        point = actor[k, "actor"]
        if point is None or any(inside(point, b) for b in row["orig"]):
            continue
        score = ratings[k, "actor"]
        hit = any(inside(point, b) for b in row["alt"])
        samples.append((score, hit, 1 if row["multi"] else control_weight, k))
    samples.sort(key=lambda t: (-t[0], t[3]))

    def stats(a):
        weight = sum(w for _, _, w, _ in a)
        hit = sum(h for _, h, _, _ in a)
        return dict(
            inspected=len(a),
            population_estimate=weight,
            known_additional_hits=hit,
            estimated_rate=hit / weight if weight else None,
        )

    # Include the row crossing the 25% budget, using only the score order.
    n = (
        int(
            np.searchsorted(
                np.cumsum([s[2] for s in samples]), sum(s[2] for s in samples) * 0.25
            )
        )
        + 1
    )
    return dict(
        all=stats(samples),
        highest_quarter=stats(samples[:n]),
        above_midpoint=stats([s for s in samples if s[0] >= 4.5]),
    )


def positive_controls(distinct, ratings):
    stats = {}
    for mode in ("original", "alternative"):
        values = np.array([ratings[r["id"], mode] for r in distinct])
        stats[mode] = dict(
            n=len(values),
            mean=float(values.mean()),
            above_midpoint=int((values >= 4.5).sum()),
        )
    return stats


def main():
    qwen = read("predictions.jsonl")
    owl = read("owl.jsonl")
    with zipfile.ZipFile(ARCHIVE) as z:
        all_rows = data(z)
        sample = cohort(z)
    multi = [r for r in sample if r["multi"]]
    distinct = [r for r in multi if r["distinct"]]
    extra = [r for r in multi if r["alt"]]
    single = [r for r in sample if not r["multi"]]
    assert (len(multi), len(extra), len(distinct), len(single)) == (59, 45, 34, 100)
    out = dict(
        n_tasks=len(set(r["task"] for r in all_rows)),
        n_click_steps=len(all_rows),
        n_multi=len(multi),
        n_explicit_additions=len(extra),
        n_disjoint=len(distinct),
        discovery=discovery(extra, qwen, owl),
        discovery_disjoint=discovery(distinct, qwen, owl),
    )
    for name, trace in [("qwen", qwen), ("owl", owl)]:
        all_multi, hard, smooth, point_error_gain = checks(multi, trace, qwen)
        out[name] = dict(
            human_point_error_reduction_over_auto=task_interval(
                extra, point_error_gain
            ),
            multi=all_multi,
            explicit=checks(extra, trace, qwen)[0]["counts"],
            disjoint=checks(distinct, trace, qwen)[0]["counts"],
            box_gain_all_clicks=task_interval(all_rows, hard),
            soft_gain_all_clicks=task_interval(all_rows, smooth),
        )
    # The control sample represents 791 single-box states.
    stats = checks(single, qwen, qwen)[0]["counts"]
    out["qwen"]["controls"] = stats
    weight = (len(all_rows) - len(multi)) / len(single)
    m = out["qwen"]["multi"]["counts"]
    totals = {
        k: m[k] + weight * stats[k]
        for k in [
            "parsed_outside_original",
            "verifier_yes",
            "added",
            "verifier_yes_recovery",
        ]
    }
    out["review_estimate"] = dict(
        weighted_counts=totals,
        random_review_yield=totals["added"] / totals["parsed_outside_original"],
        flagged_review_yield=totals["verifier_yes_recovery"] / totals["verifier_yes"]
        if totals["verifier_yes"]
        else None,
    )
    ratings = read("ratings.jsonl")
    out["zoom_check"] = dict(
        gold=positive_controls(distinct, ratings),
        owl=rating_report(multi, owl, ratings),
        qwen=rating_report(sample, qwen, read("qwen_ratings.jsonl"), weight),
    )
    Path("results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
