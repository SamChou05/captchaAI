"""Local JSONL worker for the flight-search language-model experiment."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

MODELS = {
    "teacher": ("mlx-community/Qwen3-4B-Instruct-2507-4bit", "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"),
    "student": ("mlx-community/Qwen2.5-0.5B-Instruct-4bit", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"),
}
LOCAL = Path(__file__).resolve().parent / ".local"
# Single-token action words allow exact scoring at the model's first response
# position, using its pretrained vocabulary head and the same menu at every step.
MENU = {
    "Origin": "from", "Destination": "to", "Depart": "departure",
    "Return": "returning", "One": "oneWay", "Round": "roundTrip",
    "Add": "morePassengers", "Remove": "fewerPassengers", "First": "first",
    "Coach": "coach", "Submit": "submit",
}
ACTIONS = list(MENU.values())
WORDS = dict(zip(ACTIONS, MENU))
LORA = {"rank": 8, "scale": 12.0, "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
LAYERS = 4
SYSTEM = """You operate a flight-search form. Choose one menu action to make the current form match the requested trip. Each action is a real button and automatically enters the requested value for its field. Available actions:
Origin = enter origin city. Destination = enter destination city.
Depart = set departure day. Return = set return day.
One = set a one-way trip. Round = set a round trip.
Add = add one passenger. Remove = remove one passenger.
First = select first class. Coach = select coach class.
Submit = finish and search. Only submit when the whole form is correct.
Answer with a single action word."""


def make_messages(example):
    goal = example["goal"]
    obs = example["observation"]
    history = example.get("history", [])
    if any(x not in WORDS for x in history):
        raise ValueError("Unknown action in supplied history")
    goal_fields = (goal["Ticket Type"], goal["Departure City"], goal["Destination City"],
                   goal["Departure Day"], goal.get("Returning Day", "no return"),
                   goal["Passengers"], goal["Seat type"])
    form_fields = ("One-way" if obs["oneWay"] else "Return flight", obs["from"],
                   obs["to"], obs["departure"],
                   "no return" if obs["oneWay"] and not obs["returning"] else obs["returning"],
                   obs["passengers"], "First" if obs["first"] else "Coach")
    fields = ("Trip type", "Origin city", "Destination city", "Departure day",
              "Return day", "Passengers", "Cabin")
    rows = [f"{field}: requested {target}; currently {current if current != '' else 'empty'}"
            for field, target, current in zip(fields, goal_fields, form_fields)]
    previous = ", ".join(WORDS[action] for action in history) or "(none)"
    text = "\n".join(rows) + f"\nPrevious actions: {previous}\nNext action?"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def download_model(role):
    from huggingface_hub import snapshot_download
    repo, revision = MODELS[role]
    directory = LOCAL / "language-models" / revision
    snapshot_download(repo, revision=revision, local_dir=directory,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    return directory


class Worker:
    def __init__(self, adapters, role="teacher"):
        self.repo, self.revision = MODELS[role]
        self.model_path = LOCAL / "language-models" / self.revision
        self.adapters = adapters
        if not (self.model_path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Fetch the pinned model with language.py --role {role} --download-only")
        self.model, self.tokenizer = load(str(self.model_path))
        self.model.eval()
        self.active = "base"
        encoded = [self.tokenizer.encode(word, add_special_tokens=False) for word in MENU]
        if any(len(ids) != 1 for ids in encoded):
            raise ValueError("Expected each action word to have one tokenizer token")
        self.ids = mx.array([ids[0] for ids in encoded])
        self.pad = self.tokenizer.eos_token_id

    def adapter_dir(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Adapter name must be a local identifier")
        return self.adapters / name

    def select(self, name):
        if self.active == name:
            return
        path = None if name == "base" else str(self.adapter_dir(name))
        if path is not None:
            saved = json.loads((Path(path) / "training.json").read_text())
            if saved["model_revision"] != self.revision:
                raise ValueError("Adapter was trained on a different base model")
        self.model, _ = load(str(self.model_path), adapter_path=path)
        self.model.eval()
        self.active = name

    def encode(self, example):
        text = self.tokenizer.apply_chat_template(
            make_messages(example), tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def pack(self, encodings):
        last = [len(ids) - 1 for ids in encodings]
        width = max(last) + 1
        padded = [ids + [self.pad] * (width - len(ids)) for ids in encodings]
        return mx.array(padded), mx.array(last)

    def scores(self, model, inputs, last):
        # The causal attention mask ensures right-padding cannot change earlier
        # positions. Use Qwen's original LM head only at the actual prompt ends.
        h = model.model(inputs)[mx.arange(inputs.shape[0]), last]
        logits = (model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings
                  else model.lm_head(h))
        return logits[:, self.ids].astype(mx.float32)

    def infer(self, request):
        self.select(request.get("adapter", "base"))
        temperature = float(request.get("temperature", 0))
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        mx.random.seed(int(request.get("seed", 0)))
        examples = request["examples"]
        actions = []
        for i in range(0, len(examples), 8):
            batch = [self.encode(ex) for ex in examples[i:i + 8]]
            values = self.scores(self.model, *self.pack(batch))
            selected = (mx.argmax(values, axis=1) if temperature == 0 else
                        mx.random.categorical(values / temperature))
            actions.extend(ACTIONS[index] for index in selected.tolist())
        return {"actions": actions}

    def train(self, request):
        name = request["adapter"]
        destination = self.adapter_dir(name)
        if name == "base" or destination.exists():
            raise ValueError(f"Choose an unused adapter name: {name}")
        examples = request["examples"]
        size = len(examples)
        if not size:
            raise ValueError("Need at least one labeled demonstration action")
        seed = int(request.get("seed", 0))
        batch_size = int(request.get("batch_size", 4))
        epochs = int(request.get("epochs", 3))
        if not 1 <= batch_size <= 32 or epochs < 1:
            raise ValueError("Invalid batch size or epochs")
        update_limit = int(request.get("steps", epochs * math.ceil(size / batch_size)))
        if update_limit < 1:
            raise ValueError("At least one update is required")
        x = [self.encode(example) for example in examples]
        y = [ACTIONS.index(example["action"]) for example in examples]
        # Load untouched base weights for every arm. The base load is local.
        mx.random.seed(seed)
        self.active = None
        self.model, _ = load(str(self.model_path))
        self.model.freeze()
        linear_to_lora_layers(self.model, LAYERS, LORA)
        self.model.train()
        optimizer = optim.AdamW(learning_rate=1e-4)

        def loss(model, tokens, last, labels):
            return nn.losses.cross_entropy(self.scores(model, tokens, last),
                                           labels, reduction="mean")

        gradient = nn.value_and_grad(self.model, loss)
        sampler = random.Random(seed)
        order = list(range(size))
        start = monotonic()
        losses = []
        seen = 0
        while len(losses) < update_limit:
            sampler.shuffle(order)
            for i in range(0, size, batch_size):
                indices = order[i:i + batch_size]
                tokens, last = self.pack([x[j] for j in indices])
                labels = mx.array([y[j] for j in indices])
                value, gradients = gradient(self.model, tokens, last, labels)
                optimizer.update(self.model, gradients)
                mx.eval(value, self.model.trainable_parameters(), optimizer.state)
                losses.append(value.item())
                seen += len(indices)
                if len(losses) == update_limit:
                    break
        trained = dict(tree_flatten(self.model.trainable_parameters()))
        config = {"fine_tune_type": "lora", "num_layers": LAYERS, "lora_parameters": LORA}
        self.adapters.mkdir(parents=True, exist_ok=True)
        metrics = {"adapter": name, "examples": size, "examples_seen": seen,
                   "updates": len(losses), "first_loss": losses[0], "last_loss": losses[-1],
                   "mean_loss": sum(losses) / len(losses), "seed": seed,
                   "batch_size": batch_size, "model_revision": self.revision,
                   "trainable_parameters": sum(t.size for t in trained.values()),
                   "seconds": round(monotonic() - start, 2)}
        with TemporaryDirectory(dir=self.adapters) as tmp:
            directory = Path(tmp) / name
            directory.mkdir()
            (directory / "adapter_config.json").write_text(json.dumps(config))
            (directory / "training.json").write_text(json.dumps(metrics))
            mx.save_safetensors(str(directory / "adapters.safetensors"), trained)
            directory.rename(destination)
        self.model.eval()
        self.active = name
        return metrics

    def dispatch(self, request):
        if request["op"] == "ping":
            return {"model": self.repo, "revision": self.revision, "menu": MENU,
                    "device": mx.device_info()["device_name"]}
        if request["op"] == "infer":
            return self.infer(request)
        if request["op"] == "train":
            return self.train(request)
        raise ValueError(f"Unknown operation {request['op']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--adapters", type=Path, default=LOCAL / "language-adapters")
    parser.add_argument("--role", choices=tuple(MODELS), default="teacher")
    args = parser.parse_args()
    if args.download_only:
        print(download_model(args.role))
        return
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        worker = Worker(args.adapters, args.role)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get("op") == "quit":
                    print('{"ok":true}', file=protocol, flush=True)
                    break
                result = {"ok": True, **worker.dispatch(request)}
            except Exception as error:
                result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            print(json.dumps(result), file=protocol, flush=True)


if __name__ == "__main__":
    main()
