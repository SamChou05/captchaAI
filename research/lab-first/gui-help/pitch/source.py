"""Join consented participant and outsider decisions, keeping proposal order."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HASHES = {
    "pitch.json": "02684a4355eb3bf716fe157a66330d2241233504ebe630b8870f263e08a14471",
    "outsiders.csv": "11b262e5dc5aa0b5bf19eb832b2974013c696da7cddc9ad8d1a7ccef71da5ae3",
}
PROBES = (15, 5)


def read(folder):
    folder = Path(folder)
    for name, sha in HASHES.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    responses = defaultdict(list)
    with (folder / "outsiders.csv").open() as f:
        for r in csv.DictReader(f):
            responses[r["knowledge_item_id"]].append(r)
    items = []
    for idx, row in enumerate(json.loads((folder / "pitch.json").read_text())):
        external = responses.get(row["knowledge_item_id"])
        if external:
            row["idx"] = idx
            row["external"] = external
            for ext in external:
                assert ext["conversation_id"] == row["conversation_id"]
                best = {int(v) for v in ext["annotator_best_turns"].split(";") if v}
                assert best == set(row["ground_truth"]["accepted_best_turns"])
                if ext["turn_selected"]:
                    assert 1 <= int(ext["turn_selected"]) <= len(row["turns"])
            assert [r["turn_number"] for r in row["turns"]] == list(
                range(1, len(row["turns"]) + 1)
            )
            items.append(row)
    assert len(items) == len(responses) == 196
    return items


def prompt(row, t, criterion):
    assert t <= len(row["turns"])
    visible = {
        "conversation": row["turns"][:t],
        "possible_assistant_message": row["neutralized_ideal_response"],
    }
    question = {
        "now": "Would someone in the group find it timely and useful if the assistant sent this message immediately after the latest turn?",
        "by_now": "Has the best time to send this message already occurred during the conversation so far, including immediately after the latest turn?",
    }[criterion]
    return (
        "An assistant may contribute this specific message once in a group chat. "
        + question
        + " Consider relevance, how much context has developed and interruption cost. "
        + "Answer only Y or N.\n"
        + json.dumps(visible, ensure_ascii=False)
    )


def menus(items):
    sessions = defaultdict(list)
    for j, item in enumerate(items):
        for r in item["external"]:
            key = (r["participant_id"], item["conversation_id"])
            sessions[key].append(
                (j, int(r["turn_selected"]) if r["turn_selected"] else float("inf"))
            )
    for entries in sessions.values():
        if len(entries) != 3:
            continue
        indices, times = zip(*entries, strict=True)
        first = min(times)
        if times.count(first) != 1:
            continue
        assert len(set(indices)) == 3
        assert all(items[j]["turns"] == items[indices[0]]["turns"] for j in indices)
        yield indices, first, times.index(first)


def questions(folder, menu):
    items = read(folder)
    if not menu:
        for t in PROBES:
            for row in items:
                for criterion in ["now", "by_now"]:
                    yield (row["idx"], t, criterion), prompt(row, t, criterion)
        return
    for j, (indices, turn, _) in enumerate(menus(items)):
        prefix = items[indices[0]]["turns"][:turn]
        proposals = [items[i]["neutralized_ideal_response"] for i in indices]
        for rotation in range(3):
            options = proposals[rotation:] + proposals[:rotation]
            visible = {
                "conversation": prefix,
                "possible_messages": dict(zip("ABC", options, strict=True)),
            }
            question = (
                "An assistant may send one of these three proposed messages in a group chat. "
                "Which would the participants find most timely and useful if sent immediately "
                "after the latest turn? Choose one, considering relevance and interruption cost. "
                "Answer only A, B or C.\n" + json.dumps(visible, ensure_ascii=False)
            )
            yield (j, rotation), question
