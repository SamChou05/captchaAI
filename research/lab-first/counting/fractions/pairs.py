"""Preselected Task 3 questions; choice of pairs depends on wording only."""

import hashlib
import json
from collections import defaultdict

from fetch_images import ROOT, file, name, source

# Indexes within the ordered list of published questions, omitting removed
# numerically irrelevant questions as in the public CSV. Zero-based.
COLOR = {1021: (3, 4), 1022: (1, 2), 1024: (4, 5), 1025: (2, 3)}
WHOLE = {
    972: (0, 1),
    973: (1, 2),
    974: (1, 2),
    975: (1, 2),
    976: (1, 3),
    977: (1, 3),
    982: (1, 2),
    983: (1, 2),
    984: (2, 4),
    985: (1, 3),
    986: (1, 2),
    991: (1, 2),
    992: (1, 2),
    994: (1, 2),
    995: (1, 3),
    1000: (1, 2),
    1002: (1, 2),
    1003: (1, 2),
    1004: (1, 2),
}
BROKEN = {
    q: (1, j)
    for q, j in zip(
        range(1005, 1020), [3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5, 3], strict=True
    )
}
OTHER = {
    969: (0, 1),
    970: (1, 2),
    971: (1, 2),
    978: (0, 1),
    979: (0, 1),
    980: (1, 2),
    981: (0, 1),
    987: (1, 2),
    988: (0, 1),
    989: (1, 2),
    990: (0, 1),
    993: (0, 1),
    996: (1, 2),
    997: (1, 2),
    998: (1, 2),
    999: (0, 1),
    1001: (0, 1),
    1020: (2, 3),
    1023: (2, 3),
}
TYPES = {"color": COLOR, "whole": WHOLE, "broken": BROKEN, "other": OTHER}
ITEMS = {q: (typ, i, j) for typ, ids in TYPES.items() for q, (i, j) in ids.items()}
assert set(ITEMS) == set(range(969, 1026))
INSTRUCTION = "Judge what is visible in the image. Ignore the generation quality as far as possible. Answer No if the image does not provide enough evidence to answer a question."
OPTIONS = "A = both yes, B = first yes and second no, C = first no and second yes, D = both no."


def question(item, kind):
    if kind == "pair":
        return f"{INSTRUCTION} Which answers describe this image?\nFirst: {item['first']}\nSecond: {item['second']}\n{OPTIONS}\nRespond with a single letter A, B, C or D."
    return f"{INSTRUCTION} {item[kind]} Respond with only Yes or No."


def code(s):
    return hashlib.sha256(("fraction.v1|" + s).encode()).hexdigest()[:16]


def samples():
    d = defaultdict(dict)
    for r in source():
        idx = int(r["image_id"].split("_")[1])
        key = name(r)
        d[idx, key][int(r["question_id"])] = r["question"]
    data = []
    for (idx, key), qs in sorted(d.items()):
        kind, i, j = ITEMS[idx]
        first, second = sorted(qs)[i], sorted(qs)[j]
        data.append(
            {
                "id": code(key),
                "key": key,
                "model": key.split("/")[0],
                "prompt_id": idx,
                "kind": kind,
                "first": qs[first],
                "second": qs[second],
                "qa": first,
                "qb": second,
            }
        )
    return data


def make():
    rows = samples()
    assert len(rows) == 1975
    with (ROOT / "cache/model_input.jsonl").open("w") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "file": str(file(r["key"])),
                        "first": r["first"],
                        "second": r["second"],
                    }
                )
                + "\n"
            )
    grouped = {}
    for r in rows:
        x = (r["first"], r["second"])
        assert grouped.setdefault(r["prompt_id"], x) == x
    with (ROOT / "questions.tsv").open("w") as f:
        print("prompt_id\tcohort\tfirst\tsecond", file=f)
        for k, (a, b) in grouped.items():
            print(k, ITEMS[k][0], a, b, sep="\t", file=f)


if __name__ == "__main__":
    make()
