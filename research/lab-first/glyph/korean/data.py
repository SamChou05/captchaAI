"""Reconstruct human and machine readings from the author’s original audit logs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GH = ROOT / "source/gh/results"
HF = ROOT / "source/hf"
LABELS = HF / "human_labels"
AUTHOR = "Nasser Lim"


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def obj(file):
    return json.loads((GH / file).read_text())


def ident(path):
    return "img_" + hashlib.sha256(path.replace("\\", "/").encode()).hexdigest()[:16]


def valid(s):
    return isinstance(s, str) and len(s) == 1 and "가" <= s <= "힣"


def rows():
    import pyarrow.parquet as pq

    raw = read(GH / "pilot/pilot_results_v2.jsonl")
    gold = pq.read_table(next((HF / "data/gold_pilot").glob("*.parquet"))).to_pylist()
    lookup = {r["image_id"]: r for r in gold}
    one = read(GH / "audit/human_audit_pilot.jsonl")
    two = read(GH / "audit/human_audit_pilot_phase2.jsonl")
    h1 = read(LABELS / "human_audit_pilot.jsonl")
    h2 = read(LABELS / "human_audit_pilot_phase2.jsonl")
    for left, right in [([r for r in one if r["annotator"] == AUTHOR], h1), (two, h2)]:
        for a, b in zip(left, right, strict=True):
            assert ident(a["image_path"]) == b["image_id"]
            assert all(a[key] == b[key] for key in ["label", "transcription", "target"])
    fit = {r["image_path"]: r for r in one if r["annotator"] == AUTHOR}
    other = {r["image_path"]: r for r in one if r["annotator"] != AUTHOR}
    aa = {r["image_path"]: r for r in two if r["annotator"] == AUTHOR}
    bb = {r["image_path"]: r for r in two if r["annotator"] != AUTHOR}
    assert list(aa) == list(bb)
    quality = {r["image_path"]: r for r in obj("wellformedness_eval.json")["rows"]}
    assert set(quality) == set(fit)
    out = []
    for r in raw:
        name = r["image_path"]
        av = aa.get(name, fit.get(name))
        b = bb.get(name)
        grade = lookup[ident(name)]
        assert grade["target"] == r["target"] == av["target"]
        group = b["group"] if b else "single"
        item = {
            "id": ident(name),
            "group": group,
            "target": r["target"],
            "prompt_type": r["template_id"],
        }
        for key, person in [("a", av), ("b", b), ("third", other.get(name))]:
            if not person:
                continue
            item[key + "_valid"] = person["label"] in ["text", "valid_syllable"]
            item[key + "_reading"] = (
                person["transcription"] if item[key + "_valid"] else None
            )
            item[key + "_match"] = (
                item[key + "_valid"] and item[key + "_reading"] == item["target"]
            )
            item[key + "_category"] = person["label"]
        assert grade["human_valid"] == item["a_valid"]
        item["viewer_reading"] = grade["human_reading"]
        for key in [
            "clova_reading",
            "easyocr_reading",
            "easyocr_confidence",
            "paddleocr_reading",
            "paddleocr_confidence",
        ]:
            item[key] = grade[key]
        item["area"] = r["occupancy_before"]
        if name in quality:
            item["font"] = {
                k: quality[name][k]
                for k in [
                    "predicted_char",
                    "score",
                    "margin",
                    "font_agreement",
                    "unexplained_ink",
                    "missing_ink",
                    "per_font",
                ]
            }
        out.append(item)
    return out


def main():
    import gzip

    data = rows()
    stream = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data).encode()
    (ROOT / "records.jsonl.gz").write_bytes(gzip.compress(stream, mtime=0))
    for k in ["single", "relabel", "unaudited"]:
        rs = [r for r in data if r["group"] == k]
        print(
            k,
            len(rs),
            "A valid",
            sum(d["a_valid"] for d in rs),
            "A match",
            sum(d["a_match"] for d in rs),
        )
        for col in ("clova_reading", "easyocr_reading", "paddleocr_reading"):
            print(
                col,
                "has",
                sum(valid(d[col]) for d in rs),
                "match",
                sum(d[col] == d["target"] for d in rs),
            )
    print(
        "viewer mismatch",
        Counter(
            (r["group"], r["viewer_reading"] is None)
            for r in data
            if r["a_reading"] != r["viewer_reading"]
        ),
    )
    print(
        "nonconforming A", sum(r["a_valid"] and not valid(r["a_reading"]) for r in data)
    )
    print(
        "per_font structure",
        next(d["font"]["per_font"] for d in data if "font" in d)[:1],
    )


def records():
    import gzip

    return [
        json.loads(s)
        for s in gzip.decompress((ROOT / "records.jsonl.gz").read_bytes())
        .decode()
        .splitlines()
    ]


if __name__ == "__main__":
    main()
