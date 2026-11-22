"""Audit frozen specialist predictions without loading any count labels."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path


def records(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(rows):
    ids = [v["id"] for v in rows]
    assert len(set(ids)) == len(ids)
    return ids


def summarize(rows):
    point = [r["count"] for r in rows]
    direct = [r["numeric"] for r in rows]
    return {
        "items": len(rows),
        "point_count_missing": point.count(None),
        "direct_count_missing": direct.count(None),
        "agreed": sum(a == b and a is not None for a, b in zip(point, direct)),
        "point_list_terminated": sum(r["end"] for r in rows),
        "explicit_zero": sum(r["count"] == 0 and not r["end"] for r in rows),
        "point_range": [
            min(x for x in point if x is not None),
            max(x for x in point if x is not None),
        ],
        "direct_range": [
            min(x for x in direct if x is not None),
            max(x for x in direct if x is not None),
        ],
    }


def reference_compare(items, stock):
    differences = []
    primary_agrees = 0
    coords_agree = 0
    numeric_agrees = 0
    for key, row in stock.items():
        pred = items[key]
        text = row["point"]
        triples = [
            [int(z) for z in m]
            for m in re.findall(r"<POINT_(\d+)><POINT_(\d+)><POINT_(\d+)>", text)
        ]
        nums = re.search(r"a total of (\d+)", text)
        if not triples:
            assert "none" in text.lower() or nums or text.strip() == "0"
        count = len(triples) if triples else int(nums[1]) if nums else 0
        direct = int(row["numeric"].strip().rstrip("."))
        primary_agrees += pred["count"] == count
        coords_agree += pred["points"] == triples
        numeric_agrees += pred["numeric"] == direct
        if pred["count"] != count or pred["numeric"] != direct:
            differences.append(
                dict(
                    id=key,
                    primary=pred["count"],
                    stock_primary=count,
                    direct=pred["numeric"],
                    stock_direct=direct,
                )
            )
    return dict(
        n=len(stock),
        primary_count_agrees=primary_agrees,
        all_point_tokens_agree=coords_agree,
        direct_count_agrees=numeric_agrees,
        differences=differences,
    )


def load_trace(root):
    p = root / "trace.jsonl.gz"
    rows = records(p if p.exists() else root / "trace.jsonl")
    unique(rows)
    return {r["id"]: r for r in rows}


def check(root, source=None):
    items = load_trace(root)
    summary = {"overall": summarize(items.values())}
    ids = None
    if source is not None:
        p = source / "manifest.jsonl"
        records_in = records(p)
        ids = unique(records_in)
        assert set(ids) == items.keys()
        summary["manifest_sha256"] = digest(p)
        summary["splits"] = {
            group: summarize(
                [items[r["id"]] for r in records_in if r["split"] == group]
            )
            for group in ["train", "test"]
        }
        assert all((source / r["image_path"]).is_file() for r in records_in)
        aggregate = hashlib.sha256()
        for r in records_in:
            aggregate.update(
                (r["id"] + " " + digest(source / r["image_path"]) + "\n").encode()
            )
        summary["ordered_image_hashes_sha256"] = aggregate.hexdigest()
    for file, field in [("molmopoint", "count"), ("molmopoint_direct", "numeric")]:
        path = root / (file + ".jsonl")
        output = records(path)
        ids = ids or unique(output)
        assert unique(output) == ids and set(ids) == items.keys()
        for r in output:
            assert r.keys() == {"id", "count"} and r["count"] == items[r["id"]][field]
            assert r["count"] is None or (type(r["count"]) is int and r["count"] >= 0)
        summary[file + "_sha256"] = digest(path)
    for r in items.values():
        triples = r["points"]
        if r["end"] or (r["points"] and r["seq"][-1] == 151645):
            assert r["count"] == len(triples)
            assert all(
                0 <= p < 392 and 393 <= s <= 396 and 397 <= l <= 405
                for p, s, l in triples
            )
            assert r["seq"][-1] in (152456, 151645)
            assert sum(152064 <= p < 152456 for p in r["seq"]) == r["count"]
    local = Path(__file__).parent
    raw = records(local / "stock.jsonl")
    assert unique(raw) == (local / "stock_ids.txt").read_text().splitlines()
    stock = {r["id"]: r for r in raw}
    summary["stock_check"] = reference_compare(items, stock)
    if (local / "edge.jsonl").exists():
        edge = {r["id"]: r for r in records(local / "edge.jsonl")}
        if edge.keys() <= items.keys():
            summary["stock_edge_check"] = reference_compare(items, edge)
    summary["stock_retry_counts"] = {
        k: sum(k + "_retry" in rec for rec in items.values())
        for k in ["count", "numeric", "four_tile"]
    }
    p = local / "replay32.jsonl"
    if p.exists():
        replay = records(p)
        assert set(unique(replay)) == stock.keys()
        summary["replay_check"] = {
            "n": len(replay),
            **{
                k: sum(v[k] == items[v["id"]][k] for v in replay)
                for k in ["count", "numeric", "points"]
            },
        }
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output-dir", default=Path(__file__).parent, type=Path)
    cli.add_argument(
        "--root",
        type=Path,
        help="Optional source for checking manifest order, splits and image bytes",
    )
    args = cli.parse_args()
    report = check(args.output_dir, args.root)
    local = Path(__file__).resolve().parent
    expected = local / "validation.json"
    if expected.exists() and args.output_dir.resolve() == local:
        frozen = json.loads(expected.read_text())
        for key, value in report.items():
            assert frozen[key] == value, f"Mismatch vs archived validation: {key}"
    print(json.dumps(report, indent=2))
