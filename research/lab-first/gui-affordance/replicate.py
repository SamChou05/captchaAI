"""Independent fixed-size replication of the single-element blind Codex comparison."""

import csv
import json
import sys

import numpy as np

from evaluate import examine, hash_id, load
from train import ROOT, VIS, read
from transfer import STACK

PATH = ROOT / "replication"


def inputs():
    pilot = {r["key"] for r in read(VIS / "blind_key.jsonl")}
    source = [r for r in read(VIS / "index.jsonl") if r["key"] not in pilot]
    rows = []
    for split, n in [("eval", 200), ("test", 600)]:
        x = [r for r in source if r["split"] == split]
        rows.extend(sorted(x, key=lambda r: hash_id("replication|" + r["key"]))[:n])
    rows.sort(key=lambda r: hash_id("packet|" + r["key"]))
    assert len(rows) == 800
    return rows[:400], rows[400:]


def render():
    from PIL import Image

    instructions = (VIS / "blind/instructions.txt").read_text().replace("1–80", "1–100")
    for i, batch in enumerate(inputs()):
        folder = PATH / str(i)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instructions.txt").write_text(instructions)
        for j in range(0, len(batch), 4):
            sheet = Image.new("RGB", (1176, 512), "#dedede")
            for offset, row in enumerate(batch[j : j + 4]):
                with Image.open(VIS / row["path"]) as p:
                    assert p.size == (288, 512)
                    sheet.paste(p, (offset * 296, 0))
            sheet.save(folder / f"sheet_{1 + j // 4:03d}.png", compress_level=1)
    (PATH / "keys.json").write_text(
        json.dumps([[r["key"] for r in batch] for batch in inputs()])
    )


def votes():
    batches = json.loads((PATH / "keys.json").read_text())
    responses = {}
    for i, batch in enumerate(batches):
        with (PATH / str(i) / "answers.csv").open() as f:
            rows = list(csv.reader(f))
        assert [int(row[0]) for row in rows] == list(range(1, 101))
        out = [int(p) / 100 for sheet, *ps in rows for p in ps]
        assert all(0 <= v <= 1 for v in out)
        responses.update(zip(batch, out, strict=True))
    return responses


def score():
    from evaluate import take

    d = load()
    bykey = votes()
    d["codex"] = np.array([bykey.get(k, np.nan) for k in d["keys"]])
    d = take(d, np.isfinite(d["codex"]))
    assert np.isfinite(d["qwen"]).all()
    return {
        "without_codex": examine(d, STACK),
        "with_codex": examine(d, [*STACK, "codex"]),
    }


if __name__ == "__main__":
    if "--render" in sys.argv:
        render()
    else:
        r = score()
        path = ROOT / "replication.json"
        if "--check" in sys.argv:
            assert json.loads(path.read_text()) == r
        else:
            path.write_text(json.dumps(r, indent=2) + "\n")
        for k, v in r.items():
            print(k, v["overall"]["human"])
