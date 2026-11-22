"""Separate ratings by position in each participant's contest session."""

import json
from pathlib import Path

import numpy as np
from prepare import counts, stats, survey


def run():
    cases = json.loads(Path("cold_panel.json").read_text())
    out = []
    timing = {}
    for item in cases:
        contest = item["contest"]
        labels = item["captions"]
        values = survey(f"n{contest}.zip")
        rank = values.groupby("participant_uid").cumcount() + 1
        stages = {
            "first": rank == 1,
            "next3": rank.between(2, 4),
            "fifth_tenth": rank.between(5, 10),
            "eleventh_plus": rank > 10,
        }
        stages["first4"] = rank <= 4
        stages["all"] = rank >= 1
        block = [{"contest": contest, "index": i} for i in range(len(labels))]
        for k, m in stages.items():
            timing.setdefault(k, []).append(values.loc[m, "response_time"].to_numpy())
            for side, yes in [("input", True), ("reference", False)]:
                f = values[m & (values.input == yes) & values.target.isin(labels)]
                table = counts(f).reindex(labels, fill_value=0)
                for i, v in enumerate(table.to_numpy()):
                    block[i][side + "_" + k] = v.tolist()
        out.extend(block)
    Path("cohorts.json").write_text(json.dumps(out, separators=(",", ":")))
    return {k: stats(np.concatenate(v)) for k, v in timing.items()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
