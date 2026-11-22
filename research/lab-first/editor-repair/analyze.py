"""Policy selection on validation and paired tests on held-out source images."""

import json
import re
import sys
from pathlib import Path

import numpy as np

AUTO = ["input", "whole", "pal22", "pal23", "mean", "top30", "auto_disk", "auto_guided"]
POINT = ["human_disk", "human_guided"]
MEASURES = ["lpips", "hole_mae", "iou", "edit_fraction"]


def read():
    records = list(map(json.loads, Path("metrics.jsonl").read_text().splitlines()))
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)) == 136
    return records


def table(records):
    packed = []
    for r in records:
        grouped = {}
        for key, v in r["scores"].items():
            name = re.sub(r"_[0-9]+$", "", key)
            vec = [
                v["lpips"],
                v["hole_mae"],
                v["iou"],
                v["edit_pixels"] / r["hole_pixels"],
            ]
            grouped.setdefault(name, []).append(vec)
        arms = {k: np.mean(v, axis=0) for k, v in grouped.items()}
        for policy in AUTO:
            arms[policy + "_presence"] = (
                arms[policy] if r["human_pixels"] else arms["input"]
            )
        packed.append(arms)
    return {k: np.stack([v[k] for v in packed]) for k in packed[0]}


def choose(d):
    def best(keys):
        return min(keys, key=lambda k: d[k][:, 0].mean())

    return {
        "automatic": best(AUTO),
        "detector": best(AUTO[2:]),
        "point": best(POINT),
        "presence": best([k + "_presence" for k in AUTO]),
    }


def contrast(diff):
    rng = np.random.default_rng(44)
    resamples = rng.integers(len(diff), size=(10000, len(diff)))
    limits = np.quantile(diff[resamples].mean(axis=1), [0.025, 0.975])
    return {
        "delta": float(diff.mean()),
        "ci": limits.tolist(),
        "lower": int((diff < 0).sum()),
        "same": int((diff == 0).sum()),
        "n": len(diff),
    }


def main():
    rows = read()
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(val) == 73 and len(test) == 63
    vt, tt = table(val), table(test)
    winners = choose(vt)
    a, b = winners["automatic"], winners["point"]
    tag = b.split("_")[1]
    pairs = [
        (a, "input"),
        ("human_mask", a),
        (b, a),
        (b, winners["detector"]),
        ("human_mask", winners["detector"]),
        (b, winners["presence"]),
        (b, "human_mask"),
        (b, "random_" + tag),
        (b, "auto_" + tag + "_presence"),
        ("human_mask", "input"),
        (b, "input"),
    ]
    out = {"winners": winners}
    for split, records, data in [("val", val, vt), ("test", test, tt)]:
        out[split] = {
            "n": len(records),
            "nonempty": sum(r["human_pixels"] > 0 for r in records),
            "outside_mae_median": float(np.median([r["outside_mae"] for r in records])),
            "means": {
                k: dict(zip(MEASURES, v.mean(axis=0).tolist(), strict=True))
                for k, v in data.items()
            },
        }
    out["tests"] = {
        f"{left} minus {right}": {
            metric: contrast(tt[left][:, j] - tt[right][:, j])
            for j, metric in enumerate(MEASURES[:2])
        }
        for left, right in pairs
    }
    return out


def load_rows(name):
    return list(map(json.loads, Path(name + ".jsonl").read_text().splitlines()))


def judge_summary(rows):
    result = {}
    for name in rows[0]:
        if name == "id":
            continue
        p = np.array([r[name]["p"] for r in rows])
        assert (p >= 0).all() and (p <= 1).all()
        delta = p.mean(axis=1) - 0.5
        score = contrast(delta)
        result[name] = {
            "mean": score["delta"] + 0.5,
            "ci": [v + 0.5 for v in score["ci"]],
            "favor_first": int((delta > 1e-6).sum()),
            "favor_second": int((delta < -1e-6).sum()),
            "strict_order_agreement": int(
                ((p[:, 0] - 0.5) * (p[:, 1] - 0.5) > 0).sum()
            ),
            "n": len(p),
        }
    return result


def human_support(rows):
    local = np.array([r["has_local"] for r in rows])
    counts = {k: np.array([r["hits"][k] for r in rows]) for k in rows[0]["hits"]}
    denominator = sum(r["targets"] for r in rows)
    totals = {k: float(v.sum()) for k, v in counts.items()}
    indices = np.random.default_rng(44).integers(len(rows), size=(10000, len(rows)))
    differences = {}
    for name in ("pal", "qwen", "shuffled", "center"):
        diff = counts["human"] - counts[name]
        sampled = diff[indices].sum(1) / local[indices].sum(1)
        differences[name] = {
            "delta": float(diff.sum() / local.sum()),
            "ci": np.quantile(sampled, [0.025, 0.975]).tolist(),
        }
    return {
        "n": len(rows),
        "total_ratings": denominator,
        "local_ratings": int(local.sum()),
        "hit_counts": totals,
        "human_minus_control_given_local": differences,
    }


def finish():
    result = main()
    rows = read()
    judges = load_rows("qwen")
    truth = load_rows("cotargets")
    cojudge = load_rows("cojudge")
    assert [r["id"] for r in rows if r["split"] == "test"] == [r["id"] for r in judges]
    assert len({r["id"] for r in truth}) == 58
    assert [r["id"] for r in truth] == [r["id"] for r in cojudge]
    result.update(
        judge=judge_summary(judges),
        click_support=human_support(truth),
        click_judge=judge_summary(cojudge),
    )
    return result


if __name__ == "__main__":
    print(json.dumps(finish() if "--all" in sys.argv else main(), indent=2))
