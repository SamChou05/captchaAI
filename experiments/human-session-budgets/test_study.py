import unittest

from study import budget_counts, distribution, extract, select_files


def trace(events, reward=1):
    states = [{"time": 7, "action": None}]
    for millis, typ, *rest in events:
        phase, key = (rest + [1, 0])[:2] if rest else (1, 0)
        states.append({"time": millis, "action": {"type": typ, "timing": phase, "keyCode": key}})
    return {"states": states, "rawReward": reward}


class TimingTest(unittest.TestCase):
    def test_clock_cuts_include_initial_latency_idle_and_tail(self):
        d = trace([(100, "mousedown"), (120, "mouseup"), (121, "click"), (123, "click", 3),
                   (400, "mousedown"), (430, "mouseup"), (431, "click"), (4700, "click"),
                   (4807, "click", 3)], -1)
        r = extract(d)
        self.assertEqual((r["actions"], r["chunks"], r["firstCaptured"], r["firstAction"], r["tail"]),
                         (3, [431, 4376], 100, 121, 107))
        self.assertFalse(r["success"])
        self.assertEqual(sum(r["chunks"]), r["span"])

    def test_keyboard_words_modifiers_navigation_and_partial_pointer(self):
        r = extract(trace([(10, "mousedown"), (20, "mouseup"), (21, "click"),
                           (51, "keydown", 1, 16), (53, "keydown", 1, 65), (71, "keyup", 1, 65),
                           (100, "keydown", 1, 66), (122, "keyup", 1, 66),
                           (130, "keydown", 1, 9), (150, "keyup", 1, 9),
                           (900, "mousedown")]))
        self.assertEqual((r["actions"], r["chunks"]), (4, [122, 778]))

    def test_doubleclick_scroll_and_repeated_clicks(self):
        r = extract(trace([(10, "click"), (20, "click"), (21, "dblclick"),
                           (30, "scroll"), (40, "scroll"), (70, "mousedown"), (85, "mouseup")]))
        self.assertEqual((r["actions"], r["chunks"]), (4, [20, 65]))

    def test_malformed_and_empty_clocks(self):
        for d in [trace([]), trace([(6, "click")]), trace([(10, "click"), (9, "click")]),
                  trace([(12, "unsupported")]), trace([(20, "click")], float("nan"))]:
            with self.assertRaises(ValueError):
                extract(d)

    def test_overhead_only_at_handoffs_and_cut_conservation(self):
        rows = [{"span": 6000, "chunks": [2000, 4000]}, {"span": 4000, "chunks": [4000]}]
        self.assertEqual(budget_counts(rows, 5000, 1000)["allChunksWithinBudget"], 2)
        self.assertEqual(budget_counts(rows, 5000, 1001)["allChunksWithinBudget"], 1)
        self.assertEqual(budget_counts(rows, 5000, 1001)["chunksWithinBudget"], 2)
        self.assertEqual(budget_counts(rows, 5000, 0)["wholeWithinBudget"], 1)
        self.assertEqual(distribution([-100, 100])["p50"], 0)

    def test_deterministic_selection_deduplicates_before_sampling(self):
        def file(folder, stem, blob, task="click-widget"):
            return {"type": "blob", "sha": blob, "path": f"{folder}/{task}/{task}_{stem}.json.gz"}
        f1, f2 = "2017-09-29_first-turk", "2017-10-16_second-turk"
        stem = "A" * 21
        files = [file(f1, stem + "_d1", "one"), file(f2, stem + "_d1", "diff-blob"),
                 file(f1, stem + "_d2", "two"), file(f1, "2"*20 + "_d1", "three"),
                 file(f1, "20201001", "four"), file("clean-demos", stem + "_d1", "five"),
                 file(f1, stem + "_d3", "six", "login-user")]
        selected, audit = select_files(files)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected, select_files(files[::-1])[0])
        self.assertEqual((audit["duplicatesInFrame"], audit["excludedProvenanceFilename"], audit["excludedLoginPassword"]),
                         (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
