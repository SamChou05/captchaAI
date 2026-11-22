import json, csv, numpy as np

records = {}
with open("packet/answers.csv") as src:
    for name, x, y, c, p, q, text in csv.reader(src):
        n = [int(k) for k in [x, y, c, p, q]]
        assert min(n) >= 0 and max(n) <= 100 and n[2] <= 2 and n[3] + n[4] <= 100
        assert name not in records
        records[name] = n
ids = list(json.load(open("map.json")))
assert len(records) == 160 and set(records) == set(ids)
data = np.array([records[k] for k in ids])
np.savez_compressed(
    "options.npz",
    ids=ids,
    points=data[:, None, 0:2] / 100.0,
    confidence=data[:, 2],
    expected=data[:, 3:5] / 100.0,
)
