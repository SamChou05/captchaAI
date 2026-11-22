"""Actual grid localization of object additions/subtractions in the Warwick study."""

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl


def describe(values):
    detected, hit, detection_time, location_time = values.T
    total = detection_time + location_time
    assert np.isin(hit, [0, 1]).all() and np.isfinite(total).all()
    assert min(location_time.min(), detection_time.min()) >= 0
    return {
        "n": len(hit),
        "detected": int(detected.sum()),
        "hits": int(hit.sum()),
        "detected_and_located": int((detected * hit).sum()),
        "median_location_s": float(np.median(location_time)),
        "median_total_s": float(np.median(total)),
        "warmed_hit3": int(((hit == 1) & (location_time <= 3)).sum()),
        "total_hit3": int(((hit == 1) & (total <= 3)).sum()),
        "warmed_answer3": int((location_time <= 3).sum()),
    }


def main(folder):
    book = openpyxl.load_workbook(folder / "life.xlsx", read_only=True, data_only=True)
    # intervention C. E,O,T,AD are Add_Sub. No identifying fields.
    inds = [4, 14, 19, 29]
    rows = book.active.iter_rows(min_row=3, max_col=30, values_only=True)
    headings = next(rows)
    assert all(headings[i] == "Add_Sub" for i in inds)
    values = np.array([[r[2], *(r[i] for i in inds)] for r in rows], dtype=float)
    assert values.shape == (15873, 5)
    result = {
        label: describe(values[values[:, 0] == v, 1:])
        for label, v in [("uninformed", 0), ("tutorial", 1)]
    }
    book.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
