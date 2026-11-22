"""Parse the user-facing zero option into independent category questions."""

import re

MENU_SUFFIX = "\nAnswer with only the option number."
CAP = 20


def object_questions(row):
    zero = row["question"].splitlines()[1]
    pair = re.fullmatch(r"0\. An image with no (.+?) and with no (.+?)\.", zero)
    if pair:
        assert row["choices"] == [0, 1, 2, 3, 4]
        return [(v, f"How many {v} are in the image?") for v in pair.groups()]
    single = re.fullmatch(
        r"0\. An image of a (.+?)\. There are no (.+?) ((?:on|in) the .+?)\.", zero
    )
    assert row["choices"] == [0, 2, 3] and single, zero
    scene, obj, where = single.groups()
    assert where.endswith("the " + scene)
    return [(obj, f"How many {obj} are {where}?")]


WORDS = dict(
    zip(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ],
        range(21),
    )
)
WORDS.update({"no": 0, "a single": 1})
NUMBER = "|".join(WORDS)


def named_total(answer, entity):
    """Parse e.g. 'The cake has three lit candles' from the first statement.

    Require the named object before accepting a spelled-out number. Do not
    assign numerical values to vague quantities such as many or several.
    """
    if entity == "grains of rice":
        entity = "grains"
    name = re.escape(entity[:-1]) + "s?" if entity.endswith("s") else re.escape(entity)
    pattern = (
        r"^(?:there (?:are|is)|(?:the|this) [\w-]+ (?:has|contains|shows)|i (?:see|count))\s+"
        + r"("
        + NUMBER
        + r"|\d+)\s+(?:[\w-]+\s+){0,2}"
        + name
        + r"\b"
    )
    m = re.search(pattern, answer.strip().lower())
    if m:
        return WORDS[m[1]] if m[1] in WORDS else int(m[1])
    return None


def read_named(rec):
    """Prefer a clear original answer to any retries caused by format alone."""
    for field, key in [("count", "text"), ("numeric", "numeric_text")]:
        found = named_total(rec[key], rec["entity"])
        if found is not None:
            rec[field] = min(found, CAP) if field == "count" else found
            rec[field + "_named"] = "original"
        elif rec[field] is None and field + "_retry" in rec:
            num = named_total(rec[field + "_retry"]["text"], rec["entity"])
            if num is not None:
                rec[field] = min(CAP, num) if field == "count" else num
                rec[field + "_named"] = "retry"
    return rec
