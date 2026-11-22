"""Select shorter synthetic segments by task and duration alone."""

from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import json, ast, collections, itertools, hashlib

# Named acting directions, selected before inspecting response distributions.
styles = [
    "Affection",
    "Amusement",
    "Anger",
    "Astonishment",
    "Awe",
    "Bitterness",
    "Concentration",
    "Confusion",
    "Contemplation",
    "Contempt",
    "Contentment",
    "Disappointment",
    "Disgust",
    "Doubt",
    "Elation",
    "Embarrassment",
    "Fatigue",
    "Fear",
    "Hope",
    "Impatience and Irritability",
    "Interest",
    "Longing",
    "Pride",
    "Relief",
    "Sadness",
    "Shame",
    "Sourness",
    "Teasing",
    "Thankfulness",
    "Triumph",
]
rows = pq.read_table("emonet_labels.parquet").to_pylist()
pp = np.load("emonet_pred_target.npy")
assert len(pp) == len(rows) == 12600
dst = Path("audio")
dst.mkdir(exist_ok=True)
result = []
seen = set()
i = 0
for j in range(3):
    for batch in pq.ParquetFile(f"{j}.parquet").iter_batches(100):
        for item in batch.to_pylist():
            r = rows[i]
            pred = pp[i]
            i += 1
            assert r["audio_path"] == item["audioId"]["path"]
            if r["label"] not in styles or r["duration_sec"] > 3:
                continue
            labs = ast.literal_eval(item["label"])
            got = {k: next(iter(v.values())) for part in labs for k, v in part.items()}
            assert got == json.loads(r["ratings"])
            raw = item["audioId"]["bytes"]
            uid = hashlib.sha256(raw).hexdigest()
            combo = (uid, r["label"])
            if combo in seen:
                continue
            seen.add(combo)
            (dst / (uid + ".mp3")).write_bytes(raw)
            result.append(
                dict(
                    uid=uid,
                    stem=r["audio_path"].split("_")[0],
                    case=i - 1,
                    name=r["audio_path"],
                    duration=r["duration_sec"],
                    label=r["label"],
                    scores=got,
                    head=r["head_name"],
                    specialist=pred,
                )
            )
Path("metadata.json").write_text(json.dumps(result))
print(
    "total",
    len(result),
    "<1s",
    sum(r["duration"] <= 1 for r in result),
    "≤2s",
    sum(r["duration"] <= 2 for r in result),
)
pairs = collections.Counter((x["stem"], x["label"]) for x in result)
print(
    "stems",
    len({r["stem"] for r in result}),
    "repeated stem/style",
    sum(x > 1 for x in pairs.values()),
)
combos = []
for donors in itertools.combinations(range(1, 7), 3):
    if 1 not in donors:
        continue
    source = {"human-" + str(k) for k in donors}
    covered = sum(
        bool(source & set(r["scores"])) and bool(set(r["scores"]) - source)
        for r in result
    )
    combos.append((covered, donors))
print("best", sorted(combos, reverse=True)[:2])
