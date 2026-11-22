"""Score visual arbitration of disagreements between pose and flow."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cohort import AXES, gold, sample, table

HERE = Path(__file__).parent


def read(questions, indices, name):
    with (HERE / name).open() as f:
        answers = list(csv.reader(f))
    result = {}
    for j, (i, (qid, choice)) in enumerate(zip(indices, answers, strict=True)):
        assert qid == f"Q{j+1:02d}"
        result[i] = questions[i]["options"][choice]
    return result


def run(directory):
    questions = table(directory / "syn_video_test.jsonl")
    truth = np.array([gold(q) for q in questions])
    vocab = np.array(sorted({c for r in questions for c in r["options"].values()}))
    original = sample(questions)
    fresh = json.loads((HERE / "hybrid_key.json").read_text())
    old = read(questions, original, "answers.csv")
    new = read(questions, fresh, "hybrid_answers.csv")
    assert not set(new) & set(old)
    all_answers = old | new
    eligible = np.isin(truth, AXES)
    model = np.load(directory / "predicted.npz")
    report = {
        "fresh_reader": {
            "n": len(fresh),
            "correct": sum(int(new[i] == truth[i]) for i in fresh),
        }
    }
    union = set()
    for regime in ("all17", "axis8"):
        flow = vocab[model[f"full_{regime}_flow"]]
        pose = vocab[model[f"full_{regime}_pose"]]
        keep = eligible & (flow == pose)
        review = np.flatnonzero(eligible & ~keep)
        union.update(review.tolist())
        accepted = int((flow[keep] == truth[keep]).sum())
        arbitration = sum(int(all_answers[i] == truth[i]) for i in review)
        report[regime] = {
            "accepted_correct": accepted,
            "accepted_n": int(keep.sum()),
            "reader_correct": arbitration,
            "reader_n": len(review),
            "total_correct": accepted + arbitration,
            "total_n": int(eligible.sum()),
        }
    assert union - set(old) == set(
        fresh
    ), "Routed questions differ from the archived packet"
    (directory / "hybrid.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
