"""Select a blinded caption panel and independent human reference votes."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

COLUMNS = [
    "participant_uid",
    "timestamp_query_generated",
    "response_time",
    "target",
    "target_reward",
]
SEED = 31782


def survey(path):
    with ZipFile(path) as z:
        names = [
            f
            for f in z.namelist()
            if f.endswith(".csv") and not f.startswith("__MACOSX")
        ]
        assert len(names) == 1
        rows = pd.read_csv(z.open(names[0]), usecols=COLUMNS, low_memory=False)
    rows = rows.dropna(
        subset=["target", "participant_uid", "timestamp_query_generated"]
    )
    rows = rows[rows.target_reward.isin([1, 2, 3])].copy()
    rows["target"] = rows.target.str.strip()
    rows = rows[rows.target.str.len() > 0]
    rows = rows.sort_values("timestamp_query_generated", kind="stable").drop_duplicates(
        ["target", "participant_uid"]
    )
    rows["first"] = ~rows.participant_uid.duplicated()
    choose = {
        u: hashlib.sha256(("audit31782:" + u).encode()).digest()[0] % 2 == 0
        for u in rows.participant_uid.unique()
    }
    rows["input"] = rows.participant_uid.map(choose)
    return rows


def counts(rows):
    return pd.crosstab(rows.target, rows.target_reward).reindex(
        columns=[1, 2, 3], fill_value=0
    )


def stats(ms):
    values = np.asarray(ms)
    eligible = np.isfinite(values) & (values >= 0)
    good = values[eligible]
    return {
        "count": len(values),
        "timed": int(eligible.sum()),
        "q25_median_q75": np.quantile(good, [0.25, 0.5, 0.75]).tolist(),
    }


def run(cold_panel=False):
    rng = np.random.default_rng(77316 if cold_panel else SEED)
    labels = []
    packet = []
    overall = []
    first_time = []
    panel_time = []
    audits = []
    seen = set()
    old = {}
    if cold_panel:
        old = {
            r["contest"]: set(r["captions"])
            for r in json.loads(Path("panel.json").read_text())
        }
    size = 8 if cold_panel else 16
    minimum = 8 if cold_panel else 1
    paths = [
        k
        for k in json.loads(Path("sources.json").read_text())
        if k.startswith("n") and k.endswith(".zip")
    ]
    for path in paths:
        contest = int(path[1:-4])
        rows = survey(path)
        first = rows[rows["first"]]
        assert seen.isdisjoint(first.participant_uid)
        seen.update(first.participant_uid)
        overall.append(rows.response_time.to_numpy())
        first_time.append(first.response_time.to_numpy())
        inp = counts(rows[rows.input])
        ref = counts(rows[~rows.input])
        cold = counts(first[first.input])
        available = sorted(
            (
                set(inp.index[inp.sum(axis=1) >= 32])
                & set(ref.index[ref.sum(axis=1) >= 32])
                & set(cold.index[cold.sum(axis=1) >= minimum])
            )
            - old.get(contest, set())
        )
        audits.append(
            {
                "contest": contest,
                "ratings": len(rows),
                "raters": len(first),
                "eligible": len(available),
            }
        )
        if len(available) < size:
            continue
        picks = rng.choice(available, size, replace=False).tolist()
        panel_time.append(first[first.target.isin(picks)].response_time.to_numpy())
        packet.append({"contest": contest, "captions": picks})
        for i, s in enumerate(picks):
            labels.append(
                {
                    "contest": contest,
                    "index": i,
                    "caption_words": len(s.split()),
                    "input": list(map(int, inp.loc[s])),
                    "reference": list(map(int, ref.loc[s])),
                    "cold": list(map(int, cold.loc[s])),
                }
            )
    Path("raw_cold.json" if cold_panel else "raw_counts.json").write_text(
        json.dumps(labels)
    )
    Path("cold_panel.json" if cold_panel else "panel.json").write_text(
        json.dumps(packet)
    )
    return {
        "all": stats(np.concatenate(overall)),
        "first": stats(np.concatenate(first_time)),
        "panel_first": stats(np.concatenate(panel_time)),
        "coverage": audits,
    }


if __name__ == "__main__":
    print(json.dumps({"primary": run(False), "cold": run(True)}, indent=2))
