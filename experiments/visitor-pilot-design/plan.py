"""Exact paired noninferiority power and historical anchors for a proposed pilot."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import binom


HERE = Path(__file__).resolve().parent
SEEDS = (7, 17, 27)
MARGIN = 0.10
FAMILY_ALPHA = 0.05
POWER_TARGET = 0.80
DISCORDANCES = (.15, .20, .30, .40)
GAPS = (0., -.03, -.05)
CASE_GRID = (72, *range(100, 4001, 25))
RULES = {"oneFit": 1, "allThreeFixedFits": 3}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def historical_inputs():
    directory = HERE.parent / "flight-handoff/results/qwen-flight"
    evaluation = directory / "evaluation.jsonl"
    scores = {}
    for line in evaluation.read_text().splitlines():
        r = json.loads(line)
        key = r["policy"], r["trip"]
        if key in scores:
            raise ValueError("Duplicate historical flight outcome")
        scores[key] = r["rawReward"] == 1
    table = {}
    archive = json.loads((directory / "summary.json").read_text())["paired"]
    trips = sorted(t for p,t in scores if p == "base")
    assert len(trips) == 72
    for seed in SEEDS:
        states = [(scores[f"solo-{seed}",t], scores[f"stitched-{seed}",t]) for t in trips]
        c = Counter(states)
        stored = {"soloOnly": c[True, False], "stitchedOnly": c[False, True],
                  "both": c[True, True], "neither": c[False, False]}
        assert stored == archive[str(seed)]
        table[str(seed)] = {**stored, "independentCases": len(trips),
                            "discordance": (stored["soloOnly"]+stored["stitchedOnly"])/len(trips),
                            "relayMinusWhole": (stored["stitchedOnly"]-stored["soloOnly"])/len(trips)}
    timing_path = HERE.parent / "human-session-budgets/results.json"
    timing = json.loads(timing_path.read_text())["groups"]["multipleVisits"]
    return {"flightScoreSha256": sha(evaluation), "flightQuality": table,
            "humanTimingSha256": sha(timing_path),
            "humanTiming": {"tasks":timing["tasks"], "attempts":timing["episodes"],
                            "firstChunkMedianMs":timing["firstChunkMs"]["p50"],
                            "laterChunkMedianMs":timing["laterChunksMs"]["p50"],
                            "fiveSecondBudget":timing["budgetSeconds"]["5"]["byOverheadSeconds"]}}


@lru_cache(maxsize=6)
def required_gains(n, fits, margin=MARGIN, alpha=FAMILY_ALPHA):
    """Smallest gain count for each possible total number of discordant cases."""
    if n < 1 or fits < 1 or not 0 < alpha < 1 or not 0 < margin < 1:
        raise ValueError("Invalid design parameters")
    # Each discordance category has a binomial marginal with denominator n.
    # Bound both category rates simultaneously; model fits can be dependent.
    tail = alpha / (2 * fits)
    x = np.arange(n+1)
    lower = np.zeros(n+1)
    lower[1:] = betaincinv(x[1:], n-x[1:]+1, tail)
    upper = 1 - lower[::-1]
    low = np.zeros(n+1, dtype=int)
    high = x+1  # unattainable if no observed split can pass
    while np.any(low < high):
        mid = (low+high)//2
        admissible = mid <= x
        g = np.minimum(mid, x)
        passed = admissible & (lower[g] - upper[x-g] > -margin)
        high = np.where(passed, mid, high)
        low = np.where((low < high) & ~passed, mid+1, low)
    return low


def exact_power(n, discordance, gap, fits):
    """Sum the multinomial rejection region by conditioning on discordance."""
    if not 0 <= discordance <= 1 or abs(gap) > discordance:
        raise ValueError("Incompatible rate difference and discordance")
    min_g = required_gains(n, fits)
    if not discordance:
        return float(min_g[0] == 0)
    d = np.arange(n+1)
    p_gain_given_discordance = (discordance+gap)/(2*discordance)
    probability = binom.pmf(d,n,discordance) * binom.sf(min_g-1,d,p_gain_given_discordance)
    return float(np.clip(probability.sum(),0,1))


def wilson(successes, n, z=1.959963984540054):
    p = successes / n
    center = (p + z*z/(2*n))/(1+z*z/n)
    radius = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [center-radius, center+radius]


def calculate():
    results = {rule:{} for rule in RULES}
    for name, fits in RULES.items():
        per_fit_target = 1 - (1-POWER_TARGET)/fits
        outstanding = {(d,gap) for d in DISCORDANCES for gap in GAPS}
        for n in CASE_GRID:
            for d,gap in sorted(outstanding):
                power = exact_power(n,d,gap,fits)
                if power >= per_fit_target:
                    results[name][f"d{d:.2f}_gap{gap:.2f}"] = {
                        "distinctCases":n, "perFitPower":power, "jointPowerLowerBound":max(0,1-fits*(1-power))}
                    outstanding.remove((d,gap))
            if not outstanding:
                break
        if outstanding:
            raise ValueError(f"Insufficient prespecified case grid for {outstanding}")
    return {"historicalInputs":historical_inputs(),
            "assumptions":{"oneSidedFamilyAlpha":FAMILY_ALPHA,"noninferiorityMargin":MARGIN,
                           "jointPowerTarget":POWER_TARGET,"discordanceRates":DISCORDANCES,"trueRelayMinusWhole":GAPS,
                           "caseGrid":"72, then 100 through 4000 in increments of 25",
                           "jointDesign":"Simultaneous exact one-sided lower bounds and union bound on missed fits"},
            "plannedCases":results,
            "chanceToPassOneFitAt72":{f"d{d:.2f}_gap{g:.2f}":exact_power(72,d,g,1)
                                       for d in DISCORDANCES for g in GAPS},
            "boundarySingleFitAtD30":{str(n):exact_power(n,.30,-MARGIN,1) for n in (72,400,1000)},
            "visitorPrecisionIllustrations":[{"successes":k,"exposures":n,"twoSidedWilson95":wilson(k,n)}
                                               for k,n in ((20,400),(80,400),(200,400),(40,80))]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(calculate(),indent=2,allow_nan=False)+"\n"
    file = HERE / "planning-numbers.json"
    if args.check:
        if json.loads(file.read_text()) != json.loads(output):
            raise ValueError("Current calculation differs from stored planning numbers")
    else:
        file.write_text(output)
