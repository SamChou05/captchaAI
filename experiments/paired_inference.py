"""Paired exact-success inference for evaluations that reuse cases across model fits."""

import math


def binomial_cdf(count, total, chance):
    """Probability of observing at most count successes in total trials."""
    if chance == 0 or count == total:
        return 1.0
    if chance == 1:
        return 0.0
    terms = (
        math.exp(math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1)
                 + k * math.log(chance) + (total - k) * math.log1p(-chance))
        for k in range(count + 1)
    )
    return math.fsum(terms)


def upper_rate(count, total, tail):
    """One-sided exact binomial upper confidence bound."""
    if count == total:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(52):
        mid = (low + high) / 2
        if binomial_cdf(count, total, mid) > tail:
            low = mid
        else:
            high = mid
    return high


def paired_comparison(whole, relay, fits):
    total = len(whole)
    if not total or len(relay) != total:
        raise ValueError('Expected matched nonempty outcome vectors')
    gained = sum(b and not a for a, b in zip(whole, relay))
    lost = sum(a and not b for a, b in zip(whole, relay))
    # Each paired difference is P(relay-only) - P(whole-only). Bound its two
    # rates conservatively over all prespecified fits. Fits reuse the same trips.
    tail = 0.05 / (2 * fits)
    minimum_gain_rate = 1 - upper_rate(total - gained, total, tail)
    lower_bound = minimum_gain_rate - upper_rate(lost, total, tail)
    return {'trips': total, 'wholeExact': sum(whole), 'relayExact': sum(relay),
            'relayOnly': gained, 'wholeOnly': lost, 'difference': (gained - lost) / total,
            'simultaneousLower95': lower_bound, 'clearsTenPointMargin': lower_bound > -0.10}
