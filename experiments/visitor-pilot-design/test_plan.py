from math import comb
from pathlib import Path
import sys
from unittest import TestCase, main

import plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_inference import paired_comparison


class PlanningTests(TestCase):
    def test_boundary_matches_original_exact_lower_bound(self):
        n = 40
        for fits in (1,3):
            required = plan.required_gains(n,fits)
            for d in (0,1,5,11,27,40):
                for gains in range(d+1):
                    whole = [False]*gains+[True]*(d-gains)+[False]*(n-d)
                    relay = [True]*gains+[False]*(n-gains)
                    archival = paired_comparison(whole,relay,fits)
                    self.assertEqual(gains >= required[d], archival["simultaneousLower95"] > -.10)

    def test_exact_sum_matches_direct_multinomial_enumeration(self):
        n,d,delta = 36,.30,-.03
        p,q = (d+delta)/2,(d-delta)/2
        threshold = plan.required_gains(n,1)
        power = 0
        for g in range(n+1):
            for l in range(n-g+1):
                if g >= threshold[g+l]:
                    power += comb(n,g)*comb(n-g,l)*p**g*q**l*(1-p-q)**(n-g-l)
        self.assertAlmostEqual(plan.exact_power(n,d,delta,1),power)

    def test_noninferiority_boundary_controls_false_positives(self):
        for n in (50,150,600):
            for d in (.1,.2,.4,.9):
                for fits in (1,3):
                    self.assertLessEqual(plan.exact_power(n,d,-.10,fits),.05/fits)
        with self.assertRaises(ValueError):
            plan.exact_power(10,.10,-.20,1)

    def test_shared_historical_cases_and_wilson_precision(self):
        anchors = plan.historical_inputs()
        self.assertEqual([round(72*v["discordance"]) for v in anchors["flightQuality"].values()], [12,21,22])
        self.assertEqual(anchors["humanTiming"]["attempts"],255)
        left,right = plan.wilson(200,400)
        self.assertAlmostEqual(left,1-right)
        self.assertLess(right-.5,.05)


if __name__ == "__main__":
    main()
