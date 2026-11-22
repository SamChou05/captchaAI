"""Join masked model outputs to source vote counts and anonymous object indices."""

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

CONCEPTS = ["mass", "fragility", "deformability"]
EXCHANGE = [1, 0, 2, 3]


def join(root):
    prior = json.loads(Path("category.json").read_text())
    info = json.loads((root / "images.json").read_text())
    records = json.loads((root / "labels.json").read_text())
    file_name = "codex_phys.txt" if root == Path(".") else "codex_measured.txt"
    reader = "".join(Path(file_name).read_text().split())
    assert len(reader) == len(records)
    predictions = {"single": np.array(json.loads((root / "single.json").read_text()))}
    for mode in ("image", "name"):
        y = np.load(root / f"qwen_{mode}.npz")["logits"].astype(float)
        assert y.shape == (len(records), 2, 4)
        predictions[mode] = softmax((y[:, 0] + y[:, 1][:, EXCHANGE]) / 2, axis=1).round(
            10
        )
    path = root / "outcomes.json"
    mass = json.loads(path.read_text()) if path.exists() else None
    seen = {}
    for i, r in enumerate(records):
        c = CONCEPTS.index(r["concept"])
        pair = [info[str(k)] for k in r["ids"]]
        r["objects"] = [seen.setdefault(obj["instance"], len(seen)) for obj in pair]
        r["names"] = [obj["cat"] for obj in pair]
        r["bins"] = [int(prior[obj["cat"]][c]) for obj in pair]
        vote = reader[i]
        r["codex"] = "lr".index(vote) if vote in "lr" else (2 if vote in "ef" else 3)
        r["side"] = int(vote in "rfv")
        for mode, pred in predictions.items():
            r[mode] = pred[i].tolist()
        if mass:
            r.update(mass[str(r["case"])])
    return records


if __name__ == "__main__":
    rows = join(Path("."))
    extra = join(Path("measured"))
    d = {"phys": rows, "measured": extra}
    Path("records.json").write_text(json.dumps(d, separators=(",", ":")))
