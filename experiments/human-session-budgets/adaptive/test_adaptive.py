from itertools import product
import unittest

from adaptive import BUDGET, cell, evaluate, operation_durations, partitions, predictor


class RuleTest(unittest.TestCase):
    def test_no_mid_typing_or_pointer_cuts(self):
        events = [(0, None, 0, 0), (1800, "mousedown", 1, 0), (1960, "click", 1, 0),
                  (1961, "click", 3, 0), (2250, "keydown", 1, 70), (2410, "keyup", 3, 70),
                  (2700, "scroll", 1, 0), (3000, "keydown", 1, 9), (3121, "keyup", 3, 9),
                  (6600, "mousedown", 1, 0)]
        states = [{"time": t, "action": {"type": kind, "timing": phase, "keyCode": key} if kind else None}
                  for t, kind, phase, key in events]
        self.assertEqual(operation_durations({"states": states, "rawReward": -1}), [1961, 1160, 3479])

    def test_terminal_phase_tail_is_not_a_new_handoff(self):
        states = [{"time": 0, "action": None},
                  {"time": 20, "action": {"type": "mousedown", "timing": 1}},
                  {"time": 50, "action": {"type": "click", "timing": 1}},
                  {"time": 52, "action": {"type": "click", "timing": 3}},
                  {"time": 55, "action": {"type": "dblclick", "timing": 3}}]
        self.assertEqual(operation_durations({"states": states, "rawReward": 1}), [55])

    def test_cross_variant_prediction_and_rare_cell_fallback(self):
        training = {"click-tab-2": [{"times": [100, 8000]}] * 100,
                    "email-inbox": [{"times": [100, 200]}] * 32 + [{"times": [3500, 590]}] * 4}
        default, cells = predictor(training, "click-tab")
        self.assertEqual(default, 200)
        self.assertEqual(cells, {cell(1, 100): 200})
        self.assertNotIn(cell(1, 3500), cells)

    def test_online_decision_uses_only_prefix(self):
        pred = (2000, {})
        for tail in ([1, 25], [4000, 200, 60], [0, 0]):
            # After 3200 ms, the first visitor has 1800 left and stops.
            self.assertEqual(partitions([3200, *tail], 2000, pred)["adaptive"][0], 3200)
        exact = partitions([3000, 2000], 2000, pred)
        self.assertEqual(exact["adaptive"], [5000])
        self.assertEqual(exact["fixed1"], [3000, 2000])

    def test_hindsight_minimality_against_every_partition(self):
        for durations in product([0, 1000, 2600, 3200, 5001], repeat=4):
            for overhead in (0, 2000, 4000):
                best = None
                for cuts in product((False, True), repeat=3):
                    chunks = [durations[0]]
                    for stop, dt in zip(cuts, durations[1:]):
                        if stop:
                            chunks.append(0)
                        chunks[-1] += dt
                    if all(t + (overhead if i else 0) <= BUDGET for i, t in enumerate(chunks)):
                        best = min(best or len(chunks), len(chunks))
                observed = partitions(durations, overhead, (1700, {}))["hindsight"]
                self.assertEqual(None if observed is None else len(observed), best)
                if observed is not None:
                    self.assertEqual(sum(observed), sum(durations))

    def test_first_visit_can_rescue_an_otherwise_impossible_unit(self):
        row = {"times": [600, 3600, 2000], "span": 6200}
        scores = evaluate(row, 2000, (1500, {}))
        self.assertFalse(scores["fixed1"]["fits"])
        self.assertTrue(scores["hindsight"]["fits"])
        self.assertEqual(scores["hindsight"]["handoffs"], 1)


if __name__ == "__main__":
    unittest.main()
