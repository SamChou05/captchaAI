"""Summarize frozen per-image scores, grouping shared prompts for paired uncertainty."""

from pathlib import Path
import csv, json, sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import items, predictions, DATA, OUT


def compare(a, b, groups):
    # Average independent model seeds before resampling prompts.
    diff = a.mean(0) - b.mean(0)
    _, groups = np.unique(groups, return_inverse=True)
    n = np.bincount(groups)
    totals = np.bincount(groups, weights=diff)
    boot = np.random.default_rng(932).integers(0, len(n), size=(2000, len(n)))
    vals = totals[boot].sum(1) / n[boot].sum(1)
    return dict(delta=float(diff.mean()), ci=list(np.quantile(vals, [0.025, 0.975])))


def contrasts(scores, groups):
    comparisons = [
        ("binary_sample", s)
        for s in [
            "binary",
            "binary_qwen",
            "binary_shuffled",
            "binary_full",
            "qwen_direct",
            "imagedoctor",
            "pickscore",
        ]
    ]
    comparisons.extend(
        ("binary_isolated", s)
        for s in ["binary_qwen_matched", "binary_sample", "qwen_direct", "imagedoctor"]
    )
    comparisons.extend(
        ("scalar_sample", s)
        for s in [
            "scalar",
            "scalar_qwen",
            "scalar_full",
            "qwen_direct",
            "imagedoctor",
            "pickscore",
        ]
    )
    return {
        a + "-" + b: compare(scores[a], scores[b], groups)
        for a, b in comparisons
        if a in scores and b in scores
    }


def summarize(scores, groups):
    return dict(
        n=len(groups),
        prompts=len(set(groups)),
        scores={name: float(a.mean()) for name, a in scores.items()},
        contrasts=contrasts(scores, groups),
    )


def spatial(external):
    rows = items(external)
    groups = np.array([r["prompt_hash"] for r in rows])
    tested = dict(np.load(OUT / ("sdg_hits.npz" if external else "rich_hits.npz")))
    prefix = "sdg_" if external else ""
    d = {r["id"] for r in map(json.loads, open(DATA / (prefix + "imagedoctor.jsonl")))}
    ds = np.array([r["id"] in d for r in rows])
    if external:
        allscores = tested.copy()
        if not ds.all():
            allscores.pop("imagedoctor", None)
        summary = summarize(allscores, groups)
        summary["by_generator"] = {}
        for name in sorted(set(r["generator"] for r in rows)):
            keep = np.array([r["generator"] == name for r in rows])
            summary["by_generator"][name] = {
                n: float(v[:, keep].mean()) for n, v in allscores.items()
            }
        return summary
    present = np.load(DATA / "test_present.npy")
    result = {}
    for selection, mask in [
        ("all", np.ones(len(rows), bool)),
        ("positive", present),
        ("doctor_positive", present & ds),
    ]:
        scores = {
            n: v[:, mask]
            for n, v in tested.items()
            if n != "imagedoctor" or selection == "doctor_positive"
        }
        result[selection] = {
            "value": summarize(scores, groups[mask]),
            "hit": summarize({n: v >= 0.1667 for n, v in scores.items()}, groups[mask]),
            "majority": summarize(
                {n: v >= 0.5 for n, v in scores.items()}, groups[mask]
            ),
        }
    return result


def ranking():
    rows = items()
    id_to_i = {r["id"]: i for i, r in enumerate(rows)}
    arms = predictions(rows, False)
    scores = {
        n: -a[:, :, 2] for n, a in arms.items() if n not in ("center", "imagedoctor")
    }
    ps = {
        r["id"]: float(r["score"]) for r in csv.DictReader(open(DATA / "pickscore.csv"))
    }
    scores["pickscore"] = np.array([[ps[r["id"]] for r in rows]])
    pairs = list(csv.DictReader(open(DATA / "pairs.csv")))
    groups = np.array([r["prompt_hash"] for r in pairs])
    u, v = np.array([[id_to_i[r[c]] for c in ("left", "right")] for r in pairs]).T
    pref = np.sign([int(r["left_votes"]) - int(r["right_votes"]) for r in pairs])
    artifact = np.array([float(r["artifact_score"]) for r in rows])
    google = np.sign(np.round(artifact[u] - artifact[v], 6))
    result = {}
    for goal, truth in [
        ("independent_preference", pref),
        ("google_plausibility", google),
    ]:
        active = truth != 0
        decisions = {}
        for n, score in scores.items():
            diff = np.sign(score[:, u] - score[:, v])
            decisions[n] = 0.5 + 0.5 * diff[:, active] * truth[active]
        if goal == "independent_preference":
            decisions["google_human_rating"] = (
                0.5 + 0.5 * truth[active] * google[active]
            )[None]
        result[goal] = summarize(decisions, groups[active])
    return result


def main():
    r = dict(rich=spatial(False), external=spatial(True), ranking=ranking())
    fresh = dict(np.load(OUT / "fresh_scores.npz"))
    groups = {
        r["id"]: r["prompt_hash"]
        for r in csv.DictReader(open(DATA / "fresh_items.csv"))
    }
    ids = (OUT / "fresh_test_ids.txt").read_text().splitlines()
    labels = [groups[id] for id in ids]
    r["fresh"] = dict(
        n=len(ids),
        prompts=len(set(labels)),
        scores={k: float(a.mean()) for k, a in fresh.items()},
        contrasts={
            k: compare(fresh["one_crowd"], a, labels)
            for k, a in fresh.items()
            if k != "one_crowd"
        },
    )
    (OUT / "summary.json").write_text(json.dumps(r, indent=2) + "\n")
    for n, v in [
        ("rich", (r["rich"]["positive"]["hit"])),
        ("specialist", r["rich"]["doctor_positive"]["hit"]),
        ("external", r["external"]),
        *list(r["ranking"].items()),
    ]:
        print(n, v["n"], {k: round(s, 3) for k, s in v["scores"].items()})


if __name__ == "__main__":
    main()
