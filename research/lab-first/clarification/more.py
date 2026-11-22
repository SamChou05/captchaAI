"""Larger behavior-only precision check on independent query families."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import transfer_cases
from data import ROOT, family, groups, reserve, transfer
from evaluate import evaluate
from specialist import fit_predict


def main():
    d, all_data = groups("click"), groups("explore")
    used = {family(q) for q in [*d, *reserve(d, all_data)]}
    remaining = {q: ms for q, ms in all_data.items() if family(q) not in used}
    pairs = transfer(remaining)
    held = {family(q) for q in pairs}
    training = {q: ms for q, ms in remaining.items() if family(q) not in held}
    prediction = fit_predict(training, {q: remaining[q] for q in pairs}, ["option"])
    cases = transfer_cases(pairs, remaining, prediction["option"])
    for c in cases:
        c["fresh"] = False
    r = evaluate(cases)
    (ROOT / "more.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
