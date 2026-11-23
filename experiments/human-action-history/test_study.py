import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from prepare import action_description, prepare_step, write_zip
from study import ARMS, CONDITIONS, analyze, evaluate, histories, matrices, read_histories, split_manifest, train_models


def record():
    def candidate(uid):
        return {"backend_node_id": uid, "attributes": '{"private-proof":"a"}', "tag": "spoofed"}
    return {
        "cleaned_html": ('<html><button id="leaking" backend_node_id="10" is_original_target="yes" '
                        'aria_label="Previous"><text>Back</text></button>'
                        '<input backend_node_id="21" placeholder="City" type="text"/></html>'),
        "operation": {"op": "TYPE", "value": "future"},
        "pos_candidates": [candidate("10")], "neg_candidates": [candidate("21"), candidate("999")]}


class StudyTest(unittest.TestCase):
    def test_dom_features_independent_of_gold_annotation_order_and_unique_fields(self):
        row = record()
        original = prepare_step(row, "t", 0)
        row["pos_candidates"], row["neg_candidates"] = row["neg_candidates"][::-1], row["pos_candidates"]
        row["operation"] = {"op": "CLICK", "value": "new target"}
        row["cleaned_html"] = row["cleaned_html"].replace("leaking", "injected-secret")
        next_step = prepare_step(row, "t", 0)
        self.assertEqual(original["c"], next_step["c"])
        self.assertNotEqual(original["p"], next_step["p"])
        self.assertEqual(original["missing_nodes"], 1)
        self.assertNotIn("spoofed", str(original["c"]))
        self.assertNotIn("injected-secret", str(next_step["c"]))

    def test_history_features_never_read_current_or_future_human_action(self):
        row = prepare_step(record(), "a", 0)
        ev = [["CLICK", "link", "train"], ["TYPE", "textbox", "city"], ["SELECT", "option", "tomorrow"]]
        task = {"goal":"find city train", "steps":[row, row, row], "history": ev}
        donor = [["TYPE","searchbox","hotel"]]
        orig = list(matrices(task, donor, ARMS, False))
        edited = copy.deepcopy(task)
        edited["history"][2] = ["HOVER", "alien", "secret"]
        other = list(matrices(edited, donor, ARMS, False))
        for i in range(3):
            for m in ARMS:
                np.testing.assert_array_equal(orig[i][0][m], other[i][0][m])
        at_two = histories(ev, donor, 2)
        self.assertEqual(at_two["local"], [])
        self.assertEqual(at_two["wrong"], donor * 2)
        self.assertEqual(at_two["full"], ev[:2])
        self.assertFalse(np.array_equal(orig[2][0]["full"], orig[2][0]["local"]))
        self.assertEqual(action_description("[button] Go -> CLICK"), ["CLICK", "button", "go"])
        task["steps"][0] = {**row, "p": []}
        self.assertFalse(list(matrices(task, donor, ("full",), False))[0][1].any())

    def test_split_preserves_unseen_tasks_and_site_boundary_and_removes_duplicate_goals(self):
        rows = [dict(key=f"{i}/{j}", site=f"site{i}", domain="d", goal=f"g{i}/{j}", actions=[f"x{i}/{j}"])
                for i in range(10) for j in range(5)]
        rows.append({**rows[0], "key":"duplicate"})
        splits, removed = split_manifest(rows)
        self.assertEqual(removed, 1)
        self.assertEqual(splits, split_manifest(list(reversed(rows)))[0])
        site = lambda name: {r["site"] for r in splits[name]}
        self.assertFalse(site("unseen") & (site("train") | site("within")))
        self.assertLessEqual(site("within"), site("train"))
        self.assertEqual(sum(map(len,splits.values())), 50)

    def test_cpu_training_ranking_and_paired_export_include_uncovered_tasks(self):
        step = prepare_step(record(), "toy", 0)
        task = {"goal":"find city", "steps":[step, {**step, "p":[]}],
                "history":[["CLICK","button","previous"], ["TYPE","textbox","city"]]}
        splits = {"train":[], "within":[], "unseen":[]}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i, (split, site) in enumerate([("train", "a"), ("train", "a"), ("within", "a"), ("unseen", "b")]):
                key = str(i)
                splits[split].append({"key":key,"site":site,"domain":"domain"})
                write_zip(directory / (key+".json.gz"), task)
            donors = read_histories(directory, splits["train"])
            models, fit = train_models(directory, splits["train"], donors)
            rows = evaluate(directory, splits, donors, models)
        self.assertEqual(fit["trainingSteps"], 2)
        report = analyze(rows)["unseen"]
        self.assertEqual(report["steps"], 2)
        self.assertEqual(report["covered"], 1)
        self.assertEqual(len(report["conditions"]), len(CONDITIONS))
        self.assertLessEqual(report["conditions"]["full/full"]["top1"], 0.5)


if __name__ == "__main__":
    unittest.main()
