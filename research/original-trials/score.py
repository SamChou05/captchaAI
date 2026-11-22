"""Score the three original task banks without extracting their archives."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile


def score(name):
    with ZipFile(Path(__file__).with_name(name + ".zip")) as archive:

        def read(path):
            return archive.read(f"{name}/{path}").decode()

        rows = list(csv.reader(io.StringIO(read("recorded-choices.csv"))))
        if name == "pass-the-corner":
            key = csv.DictReader(io.StringIO(read("researcher/answer_key.csv")))
            allowed = {r["trial_id"]: [r["answer"]] for r in key}
        elif name == "whale-bath":
            trials = json.loads(read("key.json"))["trials"]
            allowed = {k: [v["correct"].upper()] for k, v in trials.items()}
        else:
            trials = json.loads(read("private/key.json"))["trials"]
            allowed = {r["id"]: r["valid_pairs"] for r in trials}
            rows = [(k, "".join(sorted(v))) for k, v in rows]
        assert len(rows) == len(allowed) and set(dict(rows)) == set(allowed)
        correct = sum(value.upper() in allowed[item] for item, value in rows)
        print(f"{name} {correct}/{len(rows)}")


if __name__ == "__main__":
    for name in ("pass-the-corner", "whale-bath", "paper-eclipse"):
        score(name)
