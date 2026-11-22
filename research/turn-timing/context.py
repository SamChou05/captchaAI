"""Which question makes a fixed recorded answer sound finished too soon?"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze import read_sources


def cases(archive):
    items, offsets, *_ = read_sources(archive)
    rows = {r["stimulus"]: y for r, y in zip(items, offsets, strict=True)}
    with (ROOT / "context_forecasts.csv").open() as f:
        predictions = list(csv.DictReader(f))
    for row in predictions:
        family = row["family"]
        constrained = rows[family + "C"]
        open_ended = rows[family + "U"]
        assert np.all(np.isfinite(constrained) ^ np.isfinite(open_ended))
        counts = []
        for times in (constrained, open_ended):
            counts.append((int(np.isfinite(times).sum()), int((times < -0.2).sum())))
        probs = [int(row["pct_A"]), int(row["pct_B"])]
        if row["condition_A"] == "U":
            probs = probs[::-1]
        use_constrained = (row["choice"] == "A") == (row["condition_A"] == "C")
        assert probs[0] == probs[1] or use_constrained == (probs[0] > probs[1])
        yield counts, probs, use_constrained


def draws(n, hits, k):
    """Possible counts among k people, with probability and held-out early rate."""
    for x in range(max(0, k - (n - hits)), min(hits, k) + 1):
        weight = math.comb(hits, x) * math.comb(n - hits, k - x) / math.comb(n, k)
        yield x, weight, (hits - x) / (n - k)


def pick(sc, su, yc, yu):
    if sc == su:
        return (yc + yu) / 2
    return yc if sc > su else yu


def score(counts, forecast, chosen):
    c, u = (hits / n for n, hits in counts)
    result = {
        "choose_constraining": c,
        "choose_unconstraining": u,
        "choose_random": (c + u) / 2,
        "choose_model": c if chosen else u,
        "model_picks_constraining": chosen,
    }
    pc, pu = forecast
    for k in (1, 3, 10):
        human = combined = probability = 0
        for xc, wc, yc in draws(*counts[0], k):
            for xu, wu, yu in draws(*counts[1], k):
                w = wc * wu
                human += w * pick(xc, xu, yc, yu)
                # Three prior observations at the model rate plus k real ones.
                combined += w * pick(3 * pc + 100 * xc, 3 * pu + 100 * xu, yc, yu)
                probability += w
        assert math.isclose(probability, 1)
        result[f"panel_{k}"] = human
        result[f"combined_{k}"] = combined
        result[f"gain_over_model_{k}"] = combined - result["choose_model"]
    return result


def summarize(archive):
    values = [score(*case) for case in cases(archive)]
    assert len(values) == 77
    draw = np.random.default_rng(9221).integers(77, size=(10000, 77))
    result = {}
    for name in values[0]:
        points = 100 * np.array([r[name] for r in values])
        lo, hi = np.quantile(points[draw].mean(axis=1), [0.025, 0.975])
        result[name] = {"mean_pct": points.mean(), "low": lo, "high": hi}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="original zipped responses")
    print(json.dumps(summarize(parser.parse_args().archive), indent=2))
