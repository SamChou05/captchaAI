"""Create anonymous numeric evaluation file after freezing the blinded forecasts."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare import SHA, getrows


def family(model):
    for prefix, category in [
        ("GPT", "GPT"),
        ("gemini", "Gemini"),
        ("SeedEdit", "Seed"),
    ]:
        if model.startswith(prefix):
            return category
    return "Other"


def main():
    rs = getrows()
    cmp = defaultdict(Counter)
    for r in rs:
        cmp[r["unique_id"]][r["winner"]] += 1
    modes = Counter()
    for cnt in cmp.values():
        winner, n = cnt.most_common(1)[0]
        second = sorted(list(cnt.values()) + [0], reverse=True)[1]
        if n >= sum(cnt.values()) * 0.5 and n - second >= 2:
            modes[winner] += 1
    audit = {
        "release_sha256": SHA,
        "votes": len(rs),
        "winners": dict(Counter(r["winner"] for r in rs)),
        "request_ids": len({r["post_id"] for r in rs}),
        "votes_per_pair": Counter(sum(x.values()) for x in cmp.values()),
        "autorater_modes": modes,
        "repeated_starts": len(rs) - len({r["start_time"] for r in rs}),
    }
    panel = json.loads(Path("private.json").read_text())
    prompts = json.loads(Path("prompts.json").read_text())
    panel = [r for r in panel if str(r["request"]) in prompts]
    with open("forecasts.csv") as f:
        forecasts = list(csv.reader(f))
    assert len(forecasts) == len(panel)
    assert [f[0] for f in forecasts] == [r["id"] for r in panel]
    assert len({tuple(r["hashes"]) for r in panel}) == len(panel)
    audit["forecasts_sha256"] = hashlib.sha256(
        Path("forecasts.csv").read_bytes()
    ).hexdigest()
    duration = [x for r in panel for x in r["durations"]]
    audit["duration_seconds_q1_median_q3"] = np.percentile(
        duration, [25, 50, 75]
    ).tolist()
    audit["release_duration_seconds_q1_median_q3"] = np.percentile(
        [float(r["duration_seconds"]) for r in rs], [25, 50, 75]
    ).tolist()
    audit["panel_yes_two_seconds"] = sum(x <= 2 for x in duration)
    audit["panel_yes_five_seconds"] = sum(x <= 5 for x in duration)
    audit["panel_winners"] = Counter(v for r in panel for v in r["votes"])
    pairs = []
    for (identity, score), r in zip(forecasts, panel):
        assert 0 <= int(score) <= 100
        pairs.append(
            {
                "id": identity,
                "request": r["request"],
                "type": r["type"],
                "family": family(r["generator"]),
                "creativity": r["creativity"],
                "model_pct_human": int(score) if r["human_a"] else 100 - int(score),
                "votes": [{"AI": 0.0, "Tie": 0.5, "Human": 1.0}[v] for v in r["votes"]],
            }
        )
    Path("pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    Path("audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
