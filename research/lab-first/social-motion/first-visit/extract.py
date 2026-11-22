"""Read only specified public behavioral fields, replace aliases with nonidentifying integers."""

import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REFS = {
    "main": (
        "garciakathy/bgs-finetuning/fed53d7d9984deed922ca48f013eb59fa2ed8c35/data/interim/similarity/all_triplets.csv",
        "46b88e5921ed1f032dc97f05d24cbd2bf71a783ba9deca91593b8900ee62444e",
    ),
    "test": (
        "garciakathy/similarity-judgments-data-driven/af6866c2e9dcb4b6d3d96c17dd5f16cc5c93d0d2/data/utils/test_triplets.csv",
        "8c24ab1a78b77c2525302d54c099cf9b40e56353798caed2179cb6ebf98fc165",
    ),
}
COLUMNS = [
    "participation",
    "task",
    "trial",
    "stim1_name",
    "stim2_name",
    "stim3_name",
    "choice",
    "response_time",
    "catch_trial_flag",
]


def extract(k, src=None):
    url, sha = REFS[k]
    if src is None:
        import requests

        blob = requests.get("https://raw.githubusercontent.com/" + url, timeout=35)
        blob.raise_for_status()
        raw = blob.content
    else:
        raw = src.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    reader = csv.reader(io.StringIO(raw.decode()))
    header = next(reader)
    use = [header.index(c) for c in COLUMNS]
    aliases = {}
    out = []
    for record in reader:
        who, task, trial, a, b, c, choice, t, flag = (record[j] for j in use)
        code = aliases.setdefault(who, len(aliases))
        assert task.startswith("set") and flag == "False"
        assert abs(float(t) * 1000 - round(float(t) * 1000)) < 1e-5
        out.append(
            [
                code,
                int(task[3:]),
                int(trial),
                int(a),
                int(b),
                int(c),
                int(choice),
                round(float(t) * 1000),
            ]
        )
    return np.array(out, dtype=np.int32), set(aliases)


def main(paths):
    left, a = extract("main", paths[0] if paths else None)
    right, b = extract("test", paths[1] if paths else None)
    assert not a & b
    assert (len(a), len(b)) == (215, 17)
    assert (len(left), len(right)) == (49484, 3739)
    np.savez_compressed(ROOT / "responses.npz", main=left, test=right)


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])
