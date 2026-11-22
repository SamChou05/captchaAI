"""Prepare identical text inputs for prediction, with outcomes kept separate."""

import csv
import hashlib
import itertools
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(
    os.environ.get("CLARIFY_CACHE", "/private/tmp/lab-first/search-clarification")
)
HERE = Path(__file__).resolve().parent


RAW = "https://raw.githubusercontent.com/"
DUO = RAW + "Leila-Ta/MIMICS-Duo/21c54380fda266ec243bcb38405fa385e475cbaf/Data/"
MS = RAW + "microsoft/MIMICS/6450e8143bd380505bbf047822e41a2a3a2b474f/data/"
HITL = "https://codeload.github.com/Leila-Ta/HITL-Framework-Search-Clarification/zip/4f253e992c0823f69e33c7404cfec9d430b4c4a4"
GPT = (
    RAW
    + "Leila-Ta/On_Off-Eval-Search_Clarification/0945448a0821202f65f47c6a227c5818d14c08da/GPT3Data/"
)
FILES = {
    "panes.tsv": (
        DUO + "Task1-OfflineRating.tsv",
        "e2d6f7bb1e70c326a164befd56611a4f4ba0aeeec957a2e065b9e11314756c88",
    ),
    "claims.tsv": (
        DUO + "Task2-QualityLabelling.tsv",
        "9fd06159ed30ef440d68317748b195f37f22c8ff8077b63c27ce81bad209d9cf",
    ),
    "aspect.tsv": (
        DUO + "Task3-AspectLabelling.tsv",
        "f3d28c86da1fd64588edf5f66a37299a35e6ae636030c8a691a9151bd785ab89",
    ),
    "click.tsv": (
        DUO + "Mimics-ClickExploreSampling.tsv",
        "deedbeca278361ad9c662019b323e594a68fe305b66b1ef6af85c9eae471a36f",
    ),
    "explore.tsv": (
        MS + "MIMICS-ClickExplore.tsv",
        "7b1b5e78edb2f4ef8d5c3b6f2cdac50fc1744618c39ad96ec4f3b04733a3c849",
    ),
    "hitl.zip": (
        HITL,
        "36cb4a1943151acc3227b023145ddf67aa47526e34f398105ccf9897e9cfb8e9",
    ),
    "gpt3.txt": (
        GPT + "GPTResult(Temp=0).txt",
        "ff79a1e3083c6117da9cf94b03debd5d4a8d66e863a133085ee6da771003b3fd",
    ),
}


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in FILES.items():
        p = ROOT / name
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(url, timeout=90) as fp:
            body = fp.read()
        assert hashlib.sha256(body).hexdigest() == checksum, name
        p.write_bytes(body)


STOP_WORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "what",
        "whats",
        "are",
        "is",
        "was",
        "were",
        "when",
        "do",
        "to",
        "in",
        "of",
        "can",
        "with",
        "how",
        "i",
        "my",
        "for",
        "does",
        "and",
        "where",
        "why",
        "who",
        "which",
        "get",
        "you",
        "on",
        "from",
    ]
)


def digest(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def family(query):
    words = re.findall(r"[a-z0-9]+", query.lower())
    return next(
        (re.sub(r"[0-9]+", "#", x) for x in words if x not in STOP_WORDS), query
    )


def table(name):
    with (ROOT / (name + ".tsv")).open() as fp:
        data = csv.reader(fp, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(data)
        yield from data


def pane(row):
    options = [v for v in row[2:7] if v]
    return {
        "id": digest(*row[:7])[:20],
        "query": row[0],
        "question": row[1],
        "options": options,
        "level": row[7],
        "engagement": int(row[8]),
        "ctr": [float(v or 0) for v in row[9 : 9 + len(options)]],
    }


def groups(name):
    by = defaultdict(list)
    for row in table(name):
        by[row[0]].append(pane(row))
    return by


def transfer(data):
    out = {}
    for q, menus in data.items():
        candidates = []
        clicks = [
            m
            for m in menus
            if m["engagement"] > 0 and len(set(m["options"])) == len(m["options"])
        ]
        for a, b in itertools.permutations(clicks, 2):
            u, v = a["options"], b["options"]
            if u != v and len(set(u) & set(v)) >= 2:
                candidates.append((a, b))
        if candidates:
            out[q] = min(
                candidates, key=lambda p: digest("transfer04", p[0]["id"], p[1]["id"])
            )
    return out


def reserve(duo, explore):
    ban = {family(q) for q in duo}
    eligible = transfer({q: v for q, v in explore.items() if family(q) not in ban})
    return {
        q: eligible[q] for q in sorted(eligible, key=lambda q: digest("new04", q))[:600]
    }


def queries(duo, fresh):
    inputs = []
    for q, panes in duo.items():
        ordered = sorted(panes, key=lambda m: digest("order04", m["id"]))
        for reverse in [False, True]:
            order = ordered[::-1] if reverse else ordered
            choices = [json.dumps([m["question"], m["options"]]) for m in order]
            text = (
                "A person searched Bing for "
                + json.dumps(q)
                + ". Each alternative below is a clarification menu that could appear above the search results, containing a prompt and clickable answers in display order. Which menu would get the highest fraction of searchers clicking one of its answers? Predict real engagement."
            )
            inputs.append(format_input("pane", [m["id"] for m in order], text, choices))
    for q, panes in itertools.chain(duo.items(), fresh.items()):
        for m in panes:
            if m["engagement"] <= 0:
                continue
            text = (
                "A person searched Bing for "
                + json.dumps(q)
                + ". They see "
                + json.dumps(m["question"])
                + " with these refinements from left to right. Among people who actually click a refinement, which option will get the most clicks? Consider the likely search intents and the order shown."
            )
            inputs.append(format_input("option", [m["id"]], text, m["options"]))
    return inputs


def format_input(task, ids, text, choices):
    options = "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(choices))
    return {
        "id": digest(task, *ids)[:20],
        "task": task,
        "ids": ids,
        "n": len(choices),
        "text": text
        + "\n"
        + options
        + "\nRespond with the single uppercase letter of your choice.",
    }


def main():
    fetch()
    duo = groups("click")
    fresh = reserve(duo, groups("explore"))
    entries = queries(duo, fresh)
    assert len({s["id"] for s in entries}) == len(entries)
    p = ROOT / "questions.jsonl"
    p.write_text("".join(json.dumps(v) + "\n" for v in entries))
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "899505e5b4c8cf104b67b1640e646da1be883d6673e0305036705a9f6788e70f"
    )
    print(
        len(entries),
        len(fresh),
        len(transfer(duo)),
        hashlib.sha256(p.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
