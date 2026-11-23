"""Apply the pinned FormFactory evaluator to each completed rental application."""
from decimal import Decimal, InvalidOperation
import importlib.util
import json
from pathlib import Path
import re
import sys


def canonical_value(label, value):
    text = " ".join(str(value).casefold().split())
    if label in {"Date of Birth", "Preferred Move-in Date"}:
        match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
        if match:
            year, month, day = map(int, match.groups())
            return f"{year:04d}-{month:02d}-{day:02d}"
    if label == "Preferred Lease Term":
        match = re.fullmatch(r"(\d+)\s*(?:months?)?", text)
        if match:
            return match.group(1) + " months"
    if label in {"Monthly Income (USD)", "Maximum Monthly Rent (USD)"} and text:
        try:
            number = Decimal(text.replace(",", ""))
            if number.is_finite():
                return format(number.normalize(), "f")
        except InvalidOperation:
            pass
    return text


def score_case(evaluator, case_id, reference, predictions):
    # The upstream method normally takes a list and accepts any matching value
    # across its rows. Passing a singleton keeps credit specific to this case.
    raw = evaluator.evaluate_field_extraction([reference], predictions)
    target = {key: canonical_value(key, value) for key, value in reference.items()}
    entered = {key: canonical_value(key, value) for key, value in predictions.items()}
    result = evaluator.evaluate_field_extraction([target], entered)
    fields = {}
    for key, expected in target.items():
        normalized = evaluator.normalize_field_name(key)
        fields[key] = {
            "exact": key in entered and entered[key] == expected,
            "similarity": result["field_scores"][normalized]["similarity"],
            "rawSimilarity": raw["field_scores"][normalized]["similarity"],
        }
    exact_fields = sum(field["exact"] for field in fields.values())
    return {
        "caseId": case_id, "fields": len(fields), "exactFields": exact_fields,
        "exact": bool(fields) and exact_fields == len(fields),
        "fuzzyF1": result["overall_metrics"]["f1_score"],
        "rawFuzzyF1": raw["overall_metrics"]["f1_score"],
        "fieldScores": fields,
    }


def main():
    answers_file, evaluator_file = map(Path, sys.argv[1:])
    spec = importlib.util.spec_from_file_location("formfactory_evaluator", evaluator_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluator = module.FormFieldEvaluator(evaluation_output_dir=answers_file.parent)
    answers = json.loads(answers_file.read_text(encoding="utf-8"))
    rows = []
    for row in json.load(sys.stdin):
        case_id, predictions = row["caseId"], row["predictions"]
        if type(case_id) is not int or not 1 <= case_id <= len(answers):
            raise ValueError("Invalid case ID")
        if not isinstance(predictions, dict) or any(not isinstance(v, str) for v in predictions.values()):
            raise ValueError("Expected captured field-label to string mapping")
        rows.append(score_case(evaluator, case_id, answers[case_id - 1], predictions))
    json.dump(rows, sys.stdout)


if __name__ == "__main__":
    main()
