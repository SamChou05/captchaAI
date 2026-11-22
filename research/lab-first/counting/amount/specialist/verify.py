"""Verify count/choice coverage and consistency without any benchmark outcomes."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from menus import CAP, named_total, object_questions


def records(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(s) for s in f]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def relation(values, capped):
    a, b = values
    if a is None or b is None or capped and min(a, b) >= CAP:
        return None
    if a + b == 0:
        return 0
    if min(a, b) == 0:
        return 1
    return 2 if a < b else 3 if a == b else 4


def agreement(records):
    result = {}
    for k in ["counts", "direct_counts"]:
        rel = [
            (relation(x[k], k == "counts"), x["menu_choice"])
            for x in records
            if len(x["choices"]) == 5
        ]
        result[k] = {
            "n_determinate": sum(a is not None for a, b in rel),
            "n_agree": sum(a == b for a, b in rel),
        }
    return result


def compare(stock, items):
    result = Counter()
    differences = []
    for row in stock:
        case = items[row["id"]]
        result["images"] += 1
        original = str(case["menu_choice"])
        menu = row["menu"].strip().strip(".")
        result["menu_agrees"] += original == menu
        for i, ref in enumerate(row["objects"]):
            assert case["entities"][i] == ref["name"]
            if ref["count"] is None:
                count = named_total(ref["points"], ref["name"])
                ref["count"] = min(CAP, count) if count is not None else None
            if ref["numeric"] is None:
                ref["numeric"] = named_total(ref["direct"], ref["name"])
            primary = case["counts"][i]
            direct = case["direct_counts"][i]
            result["objects"] += 1
            result["primary_agrees"] += primary == ref["count"] and primary is not None
            result["direct_agrees"] += direct == ref["numeric"] and direct is not None
            result["stock_primary_available"] += ref["count"] is not None
            result["stock_direct_available"] += ref["numeric"] is not None
            if primary != ref["count"] or direct != ref["numeric"] or menu != original:
                differences.append(
                    {
                        "id": row["id"],
                        "slot": i,
                        "primary": [primary, ref["count"]],
                        "direct": [direct, ref["numeric"]],
                        "menu": [original, menu],
                    }
                )
    return dict(**result, differences=differences)


def check(path, source=None):
    outputs = records(path / "molmo.jsonl")
    rows = {r["id"]: r for r in outputs}
    p = path / "trace.jsonl.gz"
    traces = records(p if p.exists() else path / "trace.jsonl")
    raw = {(x["id"], x["slot"]): x for x in traces}
    expected_cases = len(rows)
    assert len(outputs) == expected_cases and expected_cases in (686, 120)
    assert len(traces) == len(raw) == (1133 if expected_cases == 686 else 120)
    result = {}
    if source:
        manifest = records(source / "manifest.jsonl")
        assert list(rows) == [r["id"] for r in manifest]
        images = hashlib.sha256()
        for a, b in zip(outputs, manifest, strict=True):
            assert a["entities"] == [name for name, _ in object_questions(b)]
            assert a["choices"] == b["choices"]
            images.update(
                (a["id"] + " " + digest(source / b["image_path"]) + "\n").encode()
            )
        result["manifest_sha256"] = digest(source / "manifest.jsonl")
        result["ordered_images_sha256"] = images.hexdigest()
    counts = Counter()
    for r in outputs:
        assert set(r) == {
            "id",
            "entities",
            "counts",
            "direct_counts",
            "choices",
            "menu_choice",
            "menu_probs",
        }
        numbers = r["choices"]
        probs = r["menu_probs"]
        choice = r["menu_choice"]
        assert len(numbers) == len(probs)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in probs)
        assert math.isclose(sum(probs), 1.0, abs_tol=2e-6)
        assert choice == numbers[probs.index(max(probs))]
        n = len(r["entities"])
        assert numbers == {1: [0, 2, 3], 2: [0, 1, 2, 3, 4]}[n]
        assert len(r["counts"]) == len(r["direct_counts"]) == n
        counts["images"] += 1
        counts["category_queries"] += n
        counts["single" if n == 1 else "comparison"] += 1
        counts["images_with_all_point_counts"] += None not in r["counts"]
        counts["images_with_all_direct_counts"] += None not in r["direct_counts"]
        counts["double_censored"] += r["counts"] == [CAP, CAP]
        for i, (x, y) in enumerate(zip(r["counts"], r["direct_counts"])):
            val = raw[r["id"], i]
            assert val["entity"] == r["entities"][i]
            assert val["count"] == x and val["numeric"] == y
            assert val["menu_choice"] == choice and val["menu_probs"] == probs
            assert x is None or type(x) is int and 0 <= x <= CAP
            assert y is None or type(y) is int and y >= 0
            counts["point_valid"] += x is not None
            counts["direct_valid"] += y is not None
            counts["either_valid"] += x is not None or y is not None
            counts["point_cap"] += x == CAP
            counts["point_retry"] += "count_retry" in val
            counts["direct_retry"] += "numeric_retry" in val
            counts["counts_agree_after_cap"] += y is not None and x == min(y, CAP)
            effective = (
                val
                if val.get("count_named") == "original"
                else val.get("count_retry", val)
            )
            counts["point_spelled_number"] += "count_named" in val
            counts["direct_spelled_number"] += "numeric_named" in val
            if x is not None and effective["points"]:
                assert min(CAP, sum(len(p) == 3 for p in effective["points"])) == x
            if not i:
                counts["menu_greedy_matches_valid_choice"] += (
                    str(choice) == val["greedy_menu_token"]
                )
    assert (counts["single"], counts["comparison"]) == (
        (239, 447) if expected_cases == 686 else (120, 0)
    )
    result.update(coverage=dict(counts), menu_relation_agreement=agreement(outputs))
    result["predictions_sha256"] = digest(path / "molmo.jsonl")
    stocks = path / "reference_check.jsonl"
    if stocks.exists():
        result["reference_check"] = compare(records(stocks), rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path(__file__).parent)
    parser.add_argument(
        "--root", type=Path, help="Optional original manifest and images"
    )
    args = parser.parse_args()
    results = check(args.folder, args.root)
    frozen = args.folder / "validation.json"
    if frozen.exists() and args.folder.resolve() == frozen.parent.resolve():
        current = json.loads(frozen.read_text())
        for k, v in results.items():
            assert current[k] == v
    print(json.dumps(results, indent=2))
