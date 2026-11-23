import unittest

from study_trials import contrast, measure


def trial(actions, reward):
    return {"states": [{"time": 0, "action": None}] + [
        {"time": t, "action": {"type": typ, "timing": phase}} for t, typ, phase in actions],
            "rawReward": reward}


class TrialTest(unittest.TestCase):
    def test_first_input_excludes_scroll_while_wall_time_keeps_it(self):
        r, error = measure(trial([(20,"scroll",1),(1100,"mousedown",1),(1200,"click",1),
                                  (1203,"click",3),(8000,"mousedown",1)], -1))
        self.assertIsNone(error)
        self.assertEqual((r["firstCaptured"], r["firstInput"], r["firstGrouped"], r["firstTwo"]),
                         (20, 1100, 20, 1200))
        self.assertTrue(r["readyInFive"])
        self.assertFalse(r["fullReward"])

    def test_fewer_than_two_requires_timely_success(self):
        actions = [(2500, "mousedown", 1), (2600, "click", 1)]
        self.assertTrue(measure(trial(actions, 1))[0]["readyInFive"])
        self.assertFalse(measure(trial(actions, -1))[0]["readyInFive"])
        self.assertFalse(measure(trial([(5800, "click", 1)], 1))[0]["readyInFive"])
        self.assertIsNone(measure(trial(actions, 1))[0]["firstTwo"])

    def test_failed_empty_trace_retains_reward_and_five_second_failure(self):
        for d in [{"states": [], "rawReward": -1}, trial([], -1)]:
            values, error = measure(d)
            self.assertIsNotNone(error)
            self.assertIsNone(values["firstInput"])
            self.assertIs(values["fullReward"], False)
            self.assertIs(values["readyInFive"], False)
        self.assertIsNone(measure({"states": [], "rawReward": 1})[0]["readyInFive"])

    def test_paired_binary_bounds_include_every_missing_assignment(self):
        rows = [{"task":"a",1:{"fullReward":True},2:{"fullReward":False}},
                {"task":"a",1:{"fullReward":False}}, {"task":"b",2:{"fullReward":True}},
                {"task":"b"}]
        r = contrast(rows, 2, "fullReward")
        self.assertEqual((r["allAssignments"],r["observedPairs"],r["pairedMean"]), (4, 1, -1))
        self.assertEqual(r["allAssignmentDifferenceBounds"], [-.5, .5])

    def test_task_balance_differs_from_record_balance(self):
        r = contrast([{"task":t,1:{"firstInput":1},2:{"firstInput":v}}
                      for t,v in [("a",4),("a",4),("a",4),("b",0)]],2,"firstInput")
        self.assertEqual((r["pairedMean"],r["pairedMedian"],r["equalTaskMean"]), (2,3,1))


if __name__ == "__main__":
    unittest.main()
