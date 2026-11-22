"""Extract small, auditable tables from the pinned public Browserbase split."""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "deps"))
import pyarrow.parquet as pq


def main():
    raw = Path("raw")
    people = defaultdict(list)
    for r in pq.read_table(next(raw.glob("*of-00001.parquet"))).to_pylist():
        people[r["task_id"]].append(
            dict(
                worker=r["annotator"],
                label={"Correct": 1, "Incorrect": 0}[r["human_judgement_outcome"]],
                reason=r["outcome_comment"],
            )
        )
    cols = [
        "task_id",
        "instruction",
        "final_answer",
        "is_aborted",
        "init_url",
        "n_screenshots",
        "gpt_eval_json",
        "uv_rubric_score",
        "uv_outcome_success",
        "mm_is_success",
        "verifier_is_success",
        "final_human_outcome_label",
        "majority_human_outcome_vote",
    ]
    trajectories = []
    for f in sorted(raw.glob("*of-00002.parquet")):
        for row in pq.read_table(f, columns=cols).to_pylist():
            row["gpt_score"] = json.loads(row.pop("gpt_eval_json"))["score"]
            row["people"] = people.pop(row["task_id"])
            assert (
                len(row["people"]) == len(set(p["worker"] for p in row["people"])) >= 2
            )
            assert (
                not row.pop("init_url")
                and not row.pop("is_aborted")
                and row["final_answer"]
            )
            trajectories.append(row)
    assert len(trajectories) == 106 and not people
    (raw / "microsoft.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in trajectories)
    )


if __name__ == "__main__":
    main()
