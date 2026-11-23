"""Count case-specific reference values that occur literally in held-out applicant prose.

Run after the experiment with its local run directory as the sole argument.
Only aggregate per-field counts are printed. A substring can occur in an unrelated
part of the document, and a paraphrase can express an absent literal correctly.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from grade import canonical_value

REVISION = "b7ef0d669d77d2afd41ff4d51ab31becbdeff30b"
BLOBS = {"data1/real_estate_rental_applications.json": "e3a5d8fec79ed3eede487b56a2496db46b0d6160",
         "data2/real_estate_rental_applications.txt": "4987b210e4c70af33debbb99c4c65c644adf6db2"}


def pinned_text(root, name):
    data = (root / name).read_bytes()
    digest = hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest()
    if digest != BLOBS[name]:
        raise ValueError(f"Unexpected benchmark asset: {name}")
    return data.decode("utf-8")


def literal_match(label, reference, narrative):
    """Return None for an empty target. Count a nonempty substring anywhere.

    >>> literal_match("City", "Lake  Town", "Previously of LAKE Town.")
    True
    >>> literal_match("Preferred Move-in Date", "2025/1/2", "Arrives on 2025-01-02.")
    True
    >>> literal_match("Maximum Monthly Rent (USD)", "1300", "USD 1,300.00 monthly")
    True
    >>> literal_match("Preferred Area", "Near transit", "A house by the bus stop")
    False
    >>> literal_match("Additional Comments", "", "Leave this section blank.") is None
    True
    """
    target = canonical_value(label, reference)
    if not target:
        return None
    text = " ".join(narrative.casefold().split())
    if label in {"Date of Birth", "Preferred Move-in Date"}:
        text = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
                      lambda hit: canonical_value(label, hit[0]), text)
    if label in {"Monthly Income (USD)", "Maximum Monthly Rent (USD)"}:
        text = re.sub(r"(?<!\w)-?\d[\d,]*(?:\.\d+)?(?!\w)",
                      lambda hit: canonical_value(label, hit[0]), text)
    if label == "Preferred Lease Term":
        text = re.sub(r"\b\d+\s*months?\b", lambda hit: canonical_value(label, hit[0]), text)
    return target in text


def audit(directory):
    design = json.loads((directory / "design.json").read_text())
    if design["revision"] != REVISION or design["development"]:
        raise ValueError("Expected the frozen main rental-study design")
    ids = design["split"]["test"]
    if len(ids) != len(set(ids)) or set(ids) & set(design["split"]["train"]):
        raise ValueError("Case IDs must be unique and disjoint")
    root = Path(__file__).parent / ".local" / "formfactory" / REVISION / "data"
    answers = json.loads(pinned_text(root, "data1/real_estate_rental_applications.json"))
    prose = re.split(r"^(\d+)\.\s+", pinned_text(root, "data2/real_estate_rental_applications.txt"),
                     flags=re.MULTILINE)
    if list(map(int, prose[1::2])) != list(range(1, len(answers) + 1)):
        raise ValueError("Applicant numbers do not align with the reference-row count")
    counts = {}
    for case_id in ids:
        if not 1 <= case_id <= len(answers):
            raise ValueError("Unknown applicant ID in design")
        for field, target in answers[case_id - 1].items():
            row = counts.setdefault(field, Counter(cases=0, emptyTargets=0, literalPresent=0, literalAbsent=0))
            match = literal_match(field, target, prose[2 * case_id])
            row["cases"] += 1
            row["emptyTargets" if match is None else "literalPresent" if match else "literalAbsent"] += 1
    return {"heldOutApplicants": len(ids), "byField": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(json.dumps(audit(parser.parse_args().run_directory), indent=2))
