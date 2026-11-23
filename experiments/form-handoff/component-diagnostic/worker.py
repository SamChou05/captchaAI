"""Inference-only rental diagnostic worker. JSON-line operations are ping, choose, value and quit."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys


FORM = Path(__file__).resolve().parents[1]
# Both scripts are named worker.py. Import the original assigned-field bypass
# by file path so loading this diagnostic as a module cannot shadow it.
spec = spec_from_file_location("rental_assigned_fields", FORM / "assigned-fields/worker.py")
assigned = module_from_spec(spec)
spec.loader.exec_module(assigned)
model = assigned.model
SEED = 413


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(record, expected):
    require(isinstance(record, dict) and set(record) == set(expected), "Unexpected payload fields")


def valid_goal(goal):
    require(isinstance(goal, str) and goal, "A nonempty narrative is required")


def field_identity(field):
    keys(field, ("name", "label", "type", "options", "value"))
    require(all(isinstance(field[key], str) and field[key] for key in ("name", "label", "type")),
            "Invalid field identity")
    require(field["name"] != model.SUBMIT and isinstance(field["options"], list), "Invalid field schema")
    return field["name"], field["type"], field["label"], tuple(model.options_for(field))


def batch(rows):
    require(isinstance(rows, list) and 1 <= len(rows) <= 4, "Expected one through four independent items")
    return rows


def value_input(worker, goal, field):
    valid_goal(goal)
    identity = field_identity(field)
    example = {"goal": goal, "observation": {"fields": [field]}, "history": []}
    prompt = model.value_prompt(example, field)
    return example, identity, prompt, worker.prompt_tokens(prompt)


class DiagnosticWorker(assigned.AssignedWorker):
    def dispatch(self, request):
        op = request["op"]
        if op == "ping":
            keys(request, ("op",))
            return super().dispatch(request)
        if op == "choose":
            keys(request, ("op", "adapter", "examples"))
            examples = batch(request["examples"])
            fields = []
            for example in examples:
                keys(example, ("goal", "observation", "history"))
                valid_goal(example["goal"])
                keys(example["observation"], ("fields",))
                controls = model.fields_for(example)
                for field in controls:
                    field_identity(field)
                require(isinstance(example["history"], list), "Expected ordered prior edits")
                for action in example["history"]:
                    keys(action, ("field", "value"))
                fields.append(controls)
            self.select(request["adapter"])
            model.mx.random.seed(SEED)
            # Bypass AssignedWorker.choose *only for scheduling*. The learned
            # policy gets exactly the menu, histories and Submit of FormWorker.
            picks = model.FormWorker.choose(self, [model.field_prompt(e) for e in examples],
                                            [len(f) + 1 for f in fields], 0)
            require(len(picks) == len(fields), "Incomplete field selection batch")
            selected = []
            for controls, index in zip(fields, picks):
                require(type(index) is int and 0 <= index <= len(controls), "Invalid field selection")
                selected.append(model.SUBMIT if index == len(controls) else controls[index]["name"])
            return {"fields": selected}
        if op == "value":
            keys(request, ("op", "adapter", "items"))
            return self.values(request["adapter"], batch(request["items"]))
        raise ValueError(f"Unsupported inference operation {op!r}")

    def values(self, adapter, items):
        self.select(adapter)
        replies, missing = [], []
        for i, item in enumerate(items):
            keys(item, ("goal", "field", "cached") if "cached" in item else ("goal", "field"))
            example, identity, prompt, tokens = value_input(self, item["goal"], item["field"])
            digest = sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
            reply = {"promptSha256": digest}
            if "cached" in item:
                old = item["cached"]
                keys(old, ("goal", "field", "value"))
                require(isinstance(old["value"], str), "Cached response must be a recorded string")
                _, old_identity, old_prompt, old_tokens = value_input(self, old["goal"], old["field"])
                require(identity == old_identity, "Cached field identity, type, label or menu order differs")
                require(old["goal"] == item["goal"] and prompt == old_prompt, "Cached value prompt differs")
                require(tokens == old_tokens, "Cached value prompt tokens differ")
                reply.update(value=old["value"], source="cache")
            else:
                missing.append((i, example))
            replies.append(reply)
        if missing:
            # AssignedWorker suppresses only the one-field scheduling prompt.
            # FormWorker.infer still chooses dropdown values or decodes free text.
            actions = self.infer({"adapter": adapter, "seed": SEED, "temperature": 0,
                                  "examples": [example for _, example in missing]})["actions"]
            require(len(actions) == len(missing), "Incomplete field value batch")
            for (index, example), action in zip(missing, actions):
                require(action["field"] == example["observation"]["fields"][0]["name"]
                        and isinstance(action["value"], str), "Unexpected predicted field or value type")
                replies[index].update(value=action["value"], source="generated")
        return {"values": replies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapters", required=True, type=Path)
    args = parser.parse_args()
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        worker = DiagnosticWorker(args.adapters, "student")
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request["op"] == "quit":
                    keys(request, ("op",))
                    print('{"ok":true}', file=protocol, flush=True)
                    break
                reply = {"ok": True, **worker.dispatch(request)}
            except Exception as error:
                reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            print(json.dumps(reply), file=protocol, flush=True)


if __name__ == "__main__":
    main()
