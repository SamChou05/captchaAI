"""Exercise the original scheduling and value paths with CPU stubs and no weights."""

from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from worker import DiagnosticWorker, model


def field(name, kind="text", options=(), value=""):
    return {"name": name, "label": name.title(), "type": kind, "options": list(options), "value": value}


def example(controls, history):
    return {"goal": "Fictional application.", "observation": {"fields": controls}, "history": history}


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.worker = object.__new__(DiagnosticWorker)
        self.worker.select = Mock()
        self.worker.model = None
        self.worker.tokenizer = object()
        self.worker.prompt_tokens = lambda pair: list((pair[0] + "\n" + pair[1]).encode())
        self.adapter = "expert-17"

    def test_selector_uses_complete_original_prompt_and_can_submit_without_value_generation(self):
        examples = [example([field("name"), field("email", value="worked")], [{"field":"email","value":"worked"}]),
                    example([field("other")], [])]
        with patch.object(model.FormWorker, "choose", autospec=True, return_value=[0, 1]) as choose, \
                patch.object(model.mx.random, "seed") as seed, patch.object(model, "batch_generate") as gen:
            output = self.worker.dispatch({"op":"choose", "adapter":self.adapter, "examples":examples})
        choose.assert_called_once_with(self.worker, [model.field_prompt(e) for e in examples], [3, 2], 0)
        self.assertEqual(output, {"fields":["name", "$submit"]})
        self.worker.select.assert_called_once_with(self.adapter)
        seed.assert_called_once_with(413)
        gen.assert_not_called()

    def test_mixed_values_keep_order_and_dispatch_original_free_and_menu_generation(self):
        cached = field("notes", value="current")
        phone = field("phone", "tel")
        menu = field("status", "select", ["Full time", "Part time"])
        goal = "Fictional application."
        items = [{"goal":goal, "field":cached, "cached":{"goal":goal, "field":dict(cached, value="earlier"), "value":""}},
                 {"goal":goal, "field":phone}, {"goal":goal,"field":menu}]
        with patch.object(model.FormWorker, "choose", autospec=True, return_value=[1]) as choose, \
                patch.object(model.mx.random, "seed") as seed, patch.object(model, "make_sampler") as sampler, \
                patch.object(model, "batch_generate", return_value=SimpleNamespace(texts=[" 555-0100\nrest"])) as gen:
            out = self.worker.dispatch({"op":"value", "adapter":self.adapter, "items":items})["values"]
        self.assertEqual([(r["source"], r["value"]) for r in out],
                         [("cache", ""), ("generated", "555-0100"), ("generated", "Part time")])
        self.assertTrue(all(c.args == (self.adapter,) for c in self.worker.select.call_args_list))
        seed.assert_called_once_with(413)
        sampler.assert_called_once_with(temp=0)
        menu_pair = model.value_prompt(example([menu], []), menu)
        choose.assert_called_once_with(self.worker, [menu_pair], [2], 0.0)
        value_pair = model.value_prompt(example([phone], []), phone)
        self.assertEqual(gen.call_args.args[2], [self.worker.prompt_tokens(value_pair)])
        self.assertEqual(gen.call_args.kwargs["max_tokens"], model.MAX_VALUE_TOKENS)
        for item, reply in zip(items, out):
            token_ids = self.worker.prompt_tokens(model.value_prompt({"goal":goal}, item["field"]))
            self.assertEqual(reply["promptSha256"], sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest())

    def test_cache_checks_identity_tokens_and_recorded_output_before_any_generation(self):
        goal = "Fictional application."
        f = field("status", "select", ["Full time", "Part time"])
        cached = {"goal":goal, "field":f, "value":"unrecognized historic prediction"}
        def request(old):
            return {"op":"value", "adapter":self.adapter,
                    "items":[{"goal":goal, "field":f}, {"goal":goal, "field":f, "cached":old}]}
        for bad in [dict(cached, goal="Other document."), dict(cached,field=dict(f, name="changed")),
                    dict(cached,field=dict(f, label="Other")), dict(cached,field=dict(f, type="unknown")),
                    dict(cached,field=dict(f, options=list(reversed(f["options"])))),
                    dict(cached,value=None), dict(cached,solution="forbidden"), None]:
            with self.subTest(bad=bad), patch.object(self.worker, "infer") as infer:
                with self.assertRaises(ValueError):
                    self.worker.dispatch(request(bad))
                infer.assert_not_called()
        self.worker.prompt_tokens = Mock(side_effect=[[1,2], [4,5], [5,4]])
        with self.assertRaisesRegex(ValueError, "tokens differ"):
            self.worker.dispatch(request(cached))

    def test_boundaries_no_training_and_unknown_keys(self):
        f = field("one")
        item = {"goal":"Doc", "field":f}
        for req in [{"op":"train"}, {"op":"value","adapter":self.adapter,"items":[]},
                    {"op":"value","adapter":self.adapter,"items":[item]*5},
                    {"op":"choose","adapter":self.adapter,"examples":[dict(example([f], []), answer="absent")]}]:
            with self.subTest(req=req), self.assertRaises(ValueError):
                self.worker.dispatch(req)


if __name__ == "__main__":
    unittest.main()
