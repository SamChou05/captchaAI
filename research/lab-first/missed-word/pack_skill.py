"""Extract literal prompt phrases and their binary judgments from the 2026 study."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def read(name):
    return pq.read_table(name + ".pq").to_pylist()


models = [
    "llm:gpt5",
    "llm:gpt5mini",
    "llm:qwen3.5-9b",
    "llm:molmo2-8b",
    "llm:gemma-3-12b-it",
]


def replies(r):
    return {q["q_id"]: q["response"] for q in r["binary_responses"]}


def main():
    prompts = {v["prompt_id"]: v for v in read("prompts")}
    human, auto = defaultdict(dict), defaultdict(dict)
    pids = {}
    for filename, scores in [("full_evaluation", human), ("full_evaluation_llm", auto)]:
        for r in read(filename):
            k = r["image_id"]
            pids[k] = r["prompt_id"]
            scores[k][r["annotator_id"]] = replies(r)
    out = []
    for k in sorted(human):
        p = prompts[pids[k]]
        txt = p["prompt"]
        if len(human[k]) < 5 or any(m not in auto[k] for m in models):
            continue
        possible = p["annotations"]
        duplicates = Counter(a["phrase"].lower() for a in possible)
        targets = []
        for it in possible:
            tag = it["uid"]
            phrase = it["phrase"]
            if not (
                1 <= len(phrase.split()) <= 4
                and txt.lower().count(phrase.lower()) == 1
                and duplicates[phrase.lower()] == 1
            ):
                continue
            if not all(
                answer.get(tag) in {"yes", "no", "unsure", "unknown"}
                for answer in list(human[k].values()) + [auto[k][m] for m in models]
            ):
                continue
            targets.append(it)
        if not 2 <= len(targets) <= 8:
            continue
        targets.sort(key=lambda it: txt.lower().index(it["phrase"].lower()))
        workers = sorted(human[k])

        def ordered(scores, targets=targets):
            return [scores[it["uid"]] for it in targets]

        out.append(
            {
                "id": k,
                "prompt": txt,
                "words": [it["phrase"] for it in targets],
                "categories": [it["skill"] for it in targets],
                "reviewer_ids": workers,
                "human": [ordered(human[k][w]) for w in workers],
                "vlms": {m[4:]: ordered(auto[k][m]) for m in models},
            }
        )
    Path("skill.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print("skill", len(out), len({x["prompt"] for x in out}))


if __name__ == "__main__":
    main()
