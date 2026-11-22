"""Evaluate hint disclosure on separate people and camera stations."""

import json
from pathlib import Path

from policy import describe, fit, summarize
from study import Study


def run():
    d = Study()
    policies, numeric, info = fit(d)
    meta = describe(d)
    meta["mean_distinct_training_images"] = info[0]
    meta["mean_correct_training_clicks"] = info[1]
    return dict(metadata=meta, results=summarize(d, policies, numeric))


if __name__ == "__main__":
    r = run()
    Path("results.json").write_text(
        json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
