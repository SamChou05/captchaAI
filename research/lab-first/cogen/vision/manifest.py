"""Blind packet of CoGen interactions with a model speaker and human listener."""

import json
import random
from pathlib import Path

rows = []
for phase in range(1, 5):
    data = json.loads(
        Path(f"interaction/r{phase}_human_model_interactions.json").read_text()
    )
    for game, actions in sorted(data.items()):
        for r in actions:
            if isinstance(r["listener"], int):
                rows.append(dict(id=f"i{len(rows):05}", phase=phase, game=game, **r))
rand = random.Random(63122)
rand.shuffle(rows)
samples = {}


def select(group, count, name):
    for r in group[:count]:
        if r["id"] not in samples:
            samples[r["id"]] = dict(r, subset=name)


full = lambda phase: [r for r in rows if r["speaker"] == "full" and r["phase"] == phase]
select(full(4), 512, "last")
select(full(1), 256, "first")
select(full(4)[512:], 512, "last")
select(full(2), 256, "second")
select(full(3), 256, "third")
select(
    [r for r in rows if r["speaker"] == "full" and r["interaction_round"] == 0],
    1000,
    "block_start",
)
path = Path("manifest.jsonl")
with path.open("w") as file:
    for r in samples.values():
        assert (
            len(r["listener_context"]) == 10 and r["gt_target"] in r["listener_context"]
        )
        row = dict(
            id=r["id"], utterance=r["chat"], listener_context=r["listener_context"]
        )
        file.write(json.dumps(row) + "\n")
