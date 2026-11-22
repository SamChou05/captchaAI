"""Independence limits, provenance, and agreement in released responses."""

from collections import Counter

from analysis import cohorts, save
from data import records, valid


def alpha(pairs):
    n = len(pairs)
    obs = sum(a != b for a, b in pairs) / n
    all_counts = Counter(v for pair in pairs for v in pair)
    expected = 1 - sum(z * (z - 1) for z in all_counts.values()) / (2 * n * (2 * n - 1))
    return 1 - obs / expected if expected else None


def stats(rows):
    out = {}
    for name, mask in cohorts(rows).items():
        rs = [r for r, use in zip(rows, mask, strict=True) if use]
        inf = {
            "n": len(rs),
            "syllables": len({r["target"] for r in rs}),
            "a_valid": sum(r["a_valid"] for r in rs),
            "a_match": sum(r["a_match"] for r in rs),
        }
        out[name] = inf
        if not all("b_valid" in r for r in rs):
            continue
        for task in ("valid", "match", "category"):
            seq = [(r["a_" + task], r["b_" + task]) for r in rs]
            inf[task] = {
                "agree": sum(a == b for a, b in seq),
                "alpha": alpha(seq),
                "matrix": dict(Counter(f"{x}/{y}" for x, y in seq)),
            }
        inf["transcription_agree_both_valid"] = sum(
            r["a_valid"] and r["b_valid"] and r["a_reading"] == r["b_reading"]
            for r in rs
        )
    out["missing_viewer_readings"] = sum(
        r["a_valid"] and not r["viewer_reading"] for r in rows
    )
    out["matches_in_viewer"] = sum(r["viewer_reading"] == r["target"] for r in rows)
    out["b_positive_invalid_string"] = sum(
        r.get("b_valid", False) and not valid(r["b_reading"]) for r in rows
    )
    third = [r for r in rows if "third_valid" in r]
    out["extra_id_log"] = {
        "n": len(third),
        "same_valid": sum(r["third_valid"] == r["a_valid"] for r in third),
        "same_transcription": sum(r["third_reading"] == r["a_reading"] for r in third),
    }
    return out


if __name__ == "__main__":
    save("provenance.json", stats(records()))
