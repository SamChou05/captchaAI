"""Check which original questions influence rendering selection."""

import csv
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fit import forecast
from results import decide
from trial import join


def run():
    d = join()
    output = {}
    for mode in ["new", "existing"]:
        p = forecast(d, mode, "qwen", False, False)
        q = forecast(d, mode, "qwen", True, False)
        samples = decide(d, p, q, prompt_breakdown=True)
        by = defaultdict(list)
        for k, val in samples:
            by[k].append(val)
        for k, x in by.items():
            idx = np.where(d["prompt_id"] == k)[0][0]
            rec = output.setdefault(
                k,
                {
                    "id": k,
                    "groups": len(x),
                    "first": d["first"][idx],
                    "second": d["second"][idx],
                },
            )
            for t in ["prior_fraction", "gated_fraction", "one_binary_fraction"]:
                rec[mode + "_" + t] = round(float(np.mean([v[t] for v in x])), 6)
    f = io.StringIO()
    w = csv.DictWriter(
        f, fieldnames=next(iter(output.values())).keys(), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(output.values())
    return f.getvalue()


if __name__ == "__main__":
    s = run()
    out = Path("prompt_selection.csv")
    if "--check" in sys.argv:
        assert out.read_text() == s
    else:
        out.write_text(s)
