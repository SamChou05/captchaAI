"""Validate source integrity, independent decisions, and all saved numerical reports."""

import gzip
import json
import subprocess
import sys
from collections import Counter

import numpy as np

from cutoff import mean, switching
from fetch import ROOT, records
from models import QUANT, count_judgments, folds, image_features, read_qwen


def main():
    rows = records("human_ratings")
    data, votes, auto, _ = image_features()
    by_image = {r["img_name"]: r for r in records("images")}
    assert len(rows) == 20300 and len(by_image) == 1089
    assert len(set(data["object"])) == 106
    assert len(set(data["count"])) == 99
    assert Counter(data["bin_label"]).most_common()[0][1] == 33
    assert len({(r["img_name"], r["participant"]) for r in rows}) == 20300
    assert Counter(Counter(r["participant"] for r in rows).values()) == {100: 203}
    sizes = Counter((r["quantifier"], r["img_name"]) for r in rows)
    assert Counter(sizes.values()) == {3: 5836, 4: 698}
    for r in rows:
        assert 0 <= float(r["value"]) <= 100
        for k in ("count", "object", "bin_label"):
            assert r[k] == by_image[r["img_name"]][k]

    hashes = json.loads(gzip.decompress((ROOT / "image_hashes.json.gz").read_bytes()))
    assert set(hashes) == set(by_image) and len(set(hashes.values())) == 1089
    raw = read_qwen()
    count_raw = json.loads((ROOT / "count_qwen.json").read_text())
    assert set(count_raw) == {str(k) for k in range(2, 101)}
    for row in list(raw.values()) + list(count_raw.values()):
        for q in QUANT:
            assert len(row[q]) == 10 and np.isfinite(row[q]).all()
    mass = [r[q + "_mass"] for r in raw.values() for q in QUANT]
    assert min(mass) > 0.99
    details = {"min_digit_mass": min(mass), "image_mean_pearson": {}, "cutoffs": {}}
    for q in QUANT:
        details["image_mean_pearson"][q] = np.corrcoef(mean(votes[q]), auto[q])[0, 1]
        image, people, _ = votes[q]
        obj = data["object"][image]
        used = np.zeros(len(image), int)
        for train, test in folds(obj, people):
            for group in (obj, people, image):
                assert set(group[train]).isdisjoint(group[test])
            used[test] += 1
        assert np.all(used == 1)

    count = data["count"]
    for source, points in [
        ("human", {q: mean(votes[q]) for q in QUANT}),
        ("qwen_image", auto),
        ("qwen_number", count_judgments(count)),
    ]:
        for q in ["a few", "few"]:
            expected = [
                np.mean(np.where(count >= k, points["many"], points[q]))
                for k in range(2, 102)
            ]
            k = int(np.argmax(expected) + 2)
            assert k == switching(count, points[q] - points["many"])
            details["cutoffs"][source + " " + q] = k
    assert (
        details["cutoffs"]["human a few"] == 17
        and details["cutoffs"]["human few"] == 13
    )
    print(json.dumps(details, indent=2), flush=True)
    for script in ("cutoff", "budgets", "linked", "personal", "decision"):
        subprocess.run(
            [sys.executable, f"{script}.py", "--check"],
            check=True,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
        )
        print("reproduced", script, flush=True)


if __name__ == "__main__":
    main()
