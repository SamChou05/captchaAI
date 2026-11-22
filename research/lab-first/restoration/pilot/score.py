"""Score consented local session exports against matched historical decisions."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

SLOTS = list("ABCD")
ABSTAIN = ["equal", "unsure", "skip"]


def agreement(item, offered, choice=None):
    """Fraction of the three reviewers ranking the selected slot first among offered."""
    indices = [SLOTS.index(c) for c in offered]
    if choice in SLOTS:
        picked = [SLOTS.index(choice)]
    else:
        # An abstention keeps the specialist's decision. Split score ties evenly.
        scores = item["scores"]
        picked = [i for i in indices if scores[i] == max(scores)]
    return mean(
        ranks[j] == min(ranks[i] for i in indices)
        for ranks in item["ranks"]
        for j in picked
    )


def metrics(records, pool):
    specialist, assisted = [], []
    for _, trial, item in records:
        offered = item["finalists"] if pool == "finalists" else SLOTS
        specialist.append(agreement(item, offered))
        assisted.append(agreement(item, offered, trial["choice"]))
    return {
        "specialist_pct": round(mean(specialist) * 100, 2),
        "with_tap_pct": round(mean(assisted) * 100, 2),
        "gain_pp": round((mean(assisted) - mean(specialist)) * 100, 2),
    }


def summarize(records, arm):
    counts = Counter(trial["choice"] for _, trial, _ in records)
    times = [
        t["elapsed_ms"]
        for _, t, _ in records
        if t["choice"] in SLOTS
        and t["fully_visible"]
        and not t["interrupted"]
        and not t["retried"]
    ]
    result = {
        "runs": len({run for run, _, _ in records}),
        "photos": len({t["group"] for _, t, _ in records}),
        "rounds": len(records),
        "picks": sum(counts[c] for c in SLOTS),
        **{c: counts[c] for c in ABSTAIN},
        "clean_timed_picks": len(times),
        "median_pick_ms": median(times) if times else None,
        "clean_picks_within_3s": sum(t <= 3000 for t in times),
        "four_favorite": metrics(records, "four"),
    }
    if arm == "pair":
        result["pair_favorite"] = metrics(records, "finalists")
    return result


def report(paths):
    folder = Path.home() / ".cache/captcha-research/restoration-pilot"
    key = json.loads((folder / "key.json").read_text())["items"]
    records = defaultdict(list)
    seen = set()
    for path in paths:
        data = json.loads(Path(path).read_text())
        arm, run, trials = data["arm"], data["run"], data["trials"]
        if (
            data["protocol"] != "refsr-tap-v1"
            or data["consent"] is not True
            or arm not in ("pair", "four")
            or run in seen
            or len(trials) != 8
            or len({t["group"] for t in trials}) != 8
            or sum(key[str(t["group"])]["stratum"] == "close" for t in trials) != 6
        ):
            raise ValueError(f"Invalid or duplicate session in {path}")
        seen.add(run)
        exposure = "prior" if data["prior_play"] else "first"
        for t in trials:
            item = key[str(t["group"])]
            order = SLOTS if arm == "four" else item["finalists"]
            if sorted(t["order"]) != order or t["choice"] not in order + ABSTAIN:
                raise ValueError(f"Invalid option in {path}")
            records[(arm, exposure, item["stratum"])].append((run, t, item))
    return {"/".join(k): summarize(v, k[0]) for k, v in records.items()}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 score.py session.json [more.json ...]")
    print(json.dumps(report(sys.argv[1:]), indent=2))
