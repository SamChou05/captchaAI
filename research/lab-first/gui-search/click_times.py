"""Recover first navigation event times from original per-action logs."""

import json
from pathlib import Path

import pandas as pd

tt = pd.read_csv("TT-interactions.csv")
tt = tt.rename(columns={"task_number": "task"})
tt["variant"] = tt.name.map(
    {"TT - plain": "TP", "TT - collapsible": "TC", "TT - overlay": "TO"}
)
tt["first_ms"] = tt.answer.map(
    lambda s: json.loads(s)[0]["at"] if pd.notna(s) and json.loads(s) else None
)
wt = pd.read_csv("WT-interactions.csv", low_memory=False)
wt = wt[wt.type == "click"].rename(
    columns={"name": "variant", "respondent_number": "respondent"}
)
keys = ["variant", "respondent", "task"]
wt = wt.groupby(keys).time.min().reset_index().rename(columns={"time": "first_ms"})
times = pd.concat([tt[[*keys, "first_ms"]], wt])
clean = pd.read_csv("tree-results.csv")
clean["first_task"] = clean.taskOrder == clean.groupby(
    ["respondent", "variant"]
).taskOrder.transform("min")
data = clean.merge(times, on=keys, how="left", validate="one_to_one")
results = {}
for study in ("T", "W"):
    group = data[data.variant.str.startswith(study) & data.firstClickName.notna()]
    for name, subset in [("all", group), ("first", group[group.first_task])]:
        x = subset.first_ms.dropna() / 1000
        results[study + name] = {
            "n": len(x),
            "n_missing": len(subset) - len(x),
            "median_s": x.median(),
            "q25_s": x.quantile(0.25),
            "q75_s": x.quantile(0.75),
            "by_2.4s": int((x <= 2.4).sum()),
        }
Path("click_times.json").write_text(json.dumps(results, indent=2) + "\n")
print(results)
