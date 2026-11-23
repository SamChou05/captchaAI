"""Regression checks for observable inputs and the two supervised decisions per edit."""

import unittest

from model import FormWorker, SUBMIT_ACTION, field_prompt, value_prompt


class LabelTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class FormPolicyTests(unittest.TestCase):
    def setUp(self):
        self.worker = FormWorker.__new__(FormWorker)
        self.worker.tokenizer = LabelTokenizer()
        self.worker.letters = list(range(26))
        self.worker.eos = 1000
        self.worker.pad = 1000
        self.worker.prompt_tokens = lambda pair: [1, 2, 3]
        self.example = {"goal": "Ada rents for six months.", "observation": {"fields": [
            {"name": "name", "label": "Name", "type": "text", "options": [], "value": "Ada"},
            {"name": "term", "label": "Lease", "type": "select", "options": ["3 Months", "6 Months"], "value": ""},
        ]}, "history": []}

    def test_all_native_fields_and_submit_remain_available_with_stable_letters(self):
        text = field_prompt(self.example)[1]
        self.assertIn("Blank fields:\nB. Lease", text)
        self.assertIn("Already filled:\nA. Name: Ada", text)
        self.assertIn("C. Submit", text)
        self.assertIn("Prior edits: (none)", text)
        self.assertIn("6 Months", value_prompt(self.example, self.example["observation"]["fields"][1])[1])

    def test_labels_cover_control_and_native_option_or_generated_text(self):
        options = self.worker.labels({**self.example, "action": {"field": "term", "value": "6 Months"}})
        self.assertEqual([t for _, t in options], [[1], [1]])
        free = self.worker.labels({**self.example, "action": {"field": "name", "value": "Ada"}})
        self.assertEqual([t for _, t in free], [[0], [65, 100, 97, 1000]])
        submit = self.worker.labels({**self.example, "action": SUBMIT_ACTION})
        self.assertEqual([t for _, t in submit], [[2]])
        _, _, positions, labels, weights = self.worker.fit_inputs([options, free, submit])
        self.assertAlmostEqual(sum(weights.tolist()), 1.0)
        self.assertEqual(len(positions), len(labels))
        self.assertEqual(positions.tolist(), [2, 2, 2, 2, 3, 4, 5, 2])

    def test_history_contains_only_supplied_session_edits(self):
        self.example["history"] = [{"field": "name", "value": "Ada"}]
        self.assertIn("Prior edits: name=Ada", field_prompt(self.example)[1])
        self.example["history"].clear()
        self.assertIn("Prior edits: (none)", field_prompt(self.example)[1])


if __name__ == "__main__":
    unittest.main()
