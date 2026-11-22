import pandas as pd

use = [
    "participant_id",
    "amt",
    "block_index",
    "trial_index",
    "image_file",
    "trial_type",
    "response_type",
]
x = pd.read_csv("memcat_raw_memory_data.csv", usecols=use)
print(x.trial_type.value_counts(), flush=True)
print(x.response_type.value_counts(), flush=True)
tid = ["participant_id", "block_index", "image_file"]
x = x.sort_values(["participant_id", "block_index", "trial_index"])
g = x.groupby(tid, sort=False)
x["lag"] = g.trial_index.diff()
x["first"] = g.response_type.transform("first")
x = x[x.lag.notna()].copy()
assert not x.duplicated(["participant_id", "image_file"]).any()
for cat, z in x.groupby("trial_type"):
    print(
        cat,
        z.lag.min(),
        z.lag.max(),
        z.image_file.iloc[0],
        z.image_file.nunique(),
        z.participant_id.nunique(),
        z.lag.value_counts().head(7).to_dict(),
        flush=True,
    )
    tag = "vigilance" if z.lag.max() < 10 else "target"
    cols = ["participant_id", "amt", "block_index", "trial_index", "image_file", "lag"]
    vals = z[cols].copy()
    vals["hit"] = (z.response_type == "Hit").astype(int)
    vals["false_alarm"] = (z["first"] == "False alarm").astype(int)
    vals.to_csv(tag + ".csv", index=False)
