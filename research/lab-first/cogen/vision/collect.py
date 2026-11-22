"""Join blinded sheets to canonical IDs, without reading outcomes."""

import json
from pathlib import Path


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def main():
    key = read("packet-key.jsonl")
    by_id = {}
    for i in range(1, 4):
        path = Path(f"blind/reader{i}")
        gold = read(path / "questions.jsonl")
        answers = read(path / "answers.jsonl")
        assert len(answers) == len(gold) == 64
        for item, answer in zip(gold, answers):
            assert item["id"] == answer["id"] and set(answer) == {"id", "choice"}
            c = answer["choice"]
            assert type(c) is int and 0 <= c <= 9
            by_id[i, item["id"]] = c
    assert len(by_id) == len(key) == 192
    with open("codex.jsonl", "w") as f:
        for row in sorted(key, key=lambda r: r["index"]):
            f.write(
                json.dumps(
                    dict(id=row["id"], choice=by_id[row["reader"], row["blind_id"]])
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
