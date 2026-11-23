"""Local pretrained field selection and value generation on visible FormFactory controls."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import random
import string
import sys
from tempfile import TemporaryDirectory
from time import monotonic

# Use the identical pinned models, LoRA configuration and local checkpoint format.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flight-handoff"))
from language import LAYERS, LORA, MODELS, Worker, download_model
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

LETTERS = string.ascii_uppercase
SUBMIT = "$submit"
MAX_VALUE_TOKENS = 40
FORM_INSTRUCTION = ("Fill in a rental form using the applicant document. Choose a blank field to edit. "
                    "If a filled value needs correcting you may choose it too. "
                    "Do not edit something that is already correct. Reply with just the menu letter. "
                    "When nothing further needs to be entered choose Submit.")
VALUE_INSTRUCTION = """You transcribe the applicant's information into one field of a rental form.
Use only the provided document. Copy the requested value without inventing missing information.
Answer with the value alone, on one line. If the information is absent, answer UNKNOWN."""
CHOICE_INSTRUCTION = """You select the value of one dropdown field for a rental form.
Use the applicant's document to decide which of the visible options to choose. Answer with one menu letter."""
SUBMIT_ACTION = {"field": SUBMIT, "value": ""}


def fields_for(example):
    fields = example["observation"]["fields"]
    if not 0 < len(fields) < len(LETTERS):
        raise ValueError("Expected between 1 and 25 visible fields")
    names = [field["name"] for field in fields]
    if len(set(names)) != len(names) or SUBMIT in names:
        raise ValueError("Field names must be unique")
    return fields


def previous(example):
    history = example.get("history", [])
    if not history:
        return "(none)"
    # Values and action order are available only when supplied by the collector.
    return ", ".join(f"{a['field']}={a['value']}" for a in history)


def display(value):
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "[blank]"
    return str(value) if value is not None and value != "" else "[blank]"


def field_prompt(example):
    fields = fields_for(example)
    blank, filled = [], []
    for i, field in enumerate(fields):
        option = f"{LETTERS[i]}. {field['label']}"
        if field.get("value") not in ("", None, []):
            filled.append(f"{option}: {display(field['value'])}")
        else:
            blank.append(option)
    text = ("Document:\n" + example["goal"] + "\n\nBlank fields:\n" + ("\n".join(blank) or "(none)") +
            "\n\nAlready filled:\n" + ("\n".join(filled) or "(none)") +
            f"\n{LETTERS[len(fields)]}. Submit\nPrior edits: " + previous(example) + "\nNext action letter:")
    return FORM_INSTRUCTION, text


def options_for(field):
    options = field.get("options") or []
    if len(options) > len(LETTERS) or any(not isinstance(s, str) or not s for s in options):
        raise ValueError("Expected up to 26 visible, nonempty option labels")
    return options


def value_prompt(example, field):
    options = options_for(field)
    prefix = f"Applicant document:\n{example['goal']}\n\nField: {field['label']}\n"
    if options:
        choices = "\n".join(f"{LETTERS[i]}. {s}" for i, s in enumerate(options))
        return CHOICE_INSTRUCTION, prefix + "Available options:\n" + choices + "\nMenu letter:"
    format_hint = {"date": "Use YYYY-MM-DD.", "number": "Use only digits and decimal point.",
                   "email": "Return just the email address.", "tel": "Preserve the phone number as written."}
    return VALUE_INSTRUCTION, prefix + format_hint.get(field["type"].lower(), "Preserve the wording.") + "\nValue:"


class FormWorker(Worker):
    def __init__(self, adapters, role):
        super().__init__(adapters, role)
        encoded = [self.tokenizer.encode(s, add_special_tokens=False) for s in LETTERS]
        if any(len(ids) != 1 for ids in encoded):
            raise ValueError("Expected available menu letters to use single tokens")
        self.letters = [ids[0] for ids in encoded]
        self.ids = mx.array(self.letters)
        self.eos = self.tokenizer.eos_token_id

    def prompt_tokens(self, pair):
        system, user = pair
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def choose(self, prompts, counts, temperature):
        tokens = [self.prompt_tokens(p) for p in prompts]
        scores = self.scores(self.model, *self.pack(tokens))
        counts = mx.array(counts)
        allowed = mx.arange(len(LETTERS))[None, :] < counts[:, None]
        scores = mx.where(allowed, scores, -float("inf"))
        selected = (mx.argmax(scores, axis=1) if temperature == 0 else
                    mx.random.categorical(scores / temperature))
        return selected.tolist()

    def infer(self, request):
        self.select(request.get("adapter", "base"))
        temperature = float(request.get("temperature", 0))
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid sampling temperature")
        mx.random.seed(int(request.get("seed", 0)))
        actions = []
        for start in range(0, len(request["examples"]), 6):
            batch = request["examples"][start:start + 6]
            fields = [fields_for(e) for e in batch]
            picks = self.choose([field_prompt(e) for e in batch],
                                [len(f) + 1 for f in fields], temperature)
            edits = [dict(SUBMIT_ACTION) for _ in batch]
            free, menus = [], []
            for i, k in enumerate(picks):
                if k == len(fields[i]):
                    continue
                field = fields[i][k]
                edits[i]["field"] = field["name"]
                (menus if options_for(field) else free).append((i, field))
            if menus:
                options = [options_for(f) for _, f in menus]
                picks = self.choose([value_prompt(batch[i], f) for i, f in menus],
                                    [len(o) for o in options], temperature)
                for j, (i, _) in enumerate(menus):
                    edits[i]["value"] = options[j][picks[j]]
            if free:
                prompts = [self.prompt_tokens(value_prompt(batch[i], f)) for i, f in free]
                outputs = batch_generate(self.model, self.tokenizer, prompts, max_tokens=MAX_VALUE_TOKENS,
                                         sampler=make_sampler(temp=temperature), verbose=False)
                for (i, _), answer in zip(free, outputs.texts):
                    value = answer.strip().splitlines()[0].strip() if answer.strip() else ""
                    edits[i]["value"] = "" if value == "UNKNOWN" else value
            actions.extend(edits)
        return {"actions": actions}

    def labels(self, example):
        fields = fields_for(example)
        action = example["action"]
        index = ([f["name"] for f in fields] + [SUBMIT]).index(action["field"])
        row = [(self.prompt_tokens(field_prompt(example)), [self.letters[index]])]
        if action["field"] == SUBMIT:
            return row
        field = fields[index]
        options = options_for(field)
        if options:
            targets = [self.letters[options.index(action["value"])]]
        else:
            text = str(action["value"]) if action["value"] != "" else "UNKNOWN"
            targets = self.tokenizer.encode(text, add_special_tokens=False)[:MAX_VALUE_TOKENS] + [self.eos]
        row.append((self.prompt_tokens(value_prompt(example, field)), targets))
        return row

    def fit_inputs(self, rows):
        # Select only answer positions for the expensive vocabulary projection.
        # Prompt text is context. Every demonstrated browser edit has total
        # weight 1, divided equally across its field and value decisions.
        sequences, rows_idx, positions, labels, weights = [], [], [], [], []
        for row in rows:
            for prompt, target in row:
                idx = len(sequences)
                sequences.append(prompt + target[:-1])
                for j, token in enumerate(target):
                    rows_idx.append(idx)
                    positions.append(len(prompt) - 1 + j)
                    labels.append(token)
                    weights.append(1 / (len(rows) * len(row) * len(target)))
        tokens, _ = self.pack(sequences)
        return tokens, mx.array(rows_idx), mx.array(positions), mx.array(labels), mx.array(weights)

    def train(self, request):
        name = request["adapter"]
        destination = self.adapter_dir(name)
        if name == "base" or destination.exists():
            raise ValueError("Choose an unused adapter name")
        labels = [self.labels(ex) for ex in request["examples"]]
        seed = int(request.get("seed", 0))
        batch = int(request.get("batch_size", 4))
        epochs = int(request.get("epochs", 3))
        if not labels or not 1 <= batch <= 32 or epochs < 1:
            raise ValueError("Expected examples, valid batch size and positive number of epochs")
        updates = int(request.get("steps", math.ceil(len(labels) / batch) * epochs))
        if updates < 1:
            raise ValueError("At least one update is required")
        self.active = None
        mx.random.seed(seed)
        self.model, _ = load(str(self.model_path))
        self.model.freeze()
        linear_to_lora_layers(self.model, LAYERS, LORA)
        self.model.train()
        optimizer = optim.AdamW(learning_rate=1e-4)

        def loss(model, tokens, rows, positions, target, weights):
            h = model.model(tokens)[rows, positions]
            logits = (model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings
                      else model.lm_head(h))
            return (nn.losses.cross_entropy(logits.astype(mx.float32), target) * weights).sum()

        gradient = nn.value_and_grad(self.model, loss)
        rng = random.Random(seed)
        order = list(range(len(labels)))
        start = monotonic()
        losses = []
        seen = 0
        while len(losses) < updates:
            rng.shuffle(order)
            for i in range(0, len(order), batch):
                indices = order[i:i + batch]
                args = self.fit_inputs([labels[j] for j in indices])
                value, grads = gradient(self.model, *args)
                optimizer.update(self.model, grads)
                mx.eval(value, self.model.trainable_parameters(), optimizer.state)
                losses.append(value.item())
                seen += len(indices)
                if len(losses) == updates:
                    break
        trained = dict(tree_flatten(self.model.trainable_parameters()))
        cfg = {"fine_tune_type": "lora", "num_layers": LAYERS, "lora_parameters": LORA}
        metrics = {"adapter": name, "examples": len(labels), "examples_seen": seen, "updates": updates,
                   "first_loss": losses[0], "last_loss": losses[-1], "mean_loss": sum(losses) / updates,
                   "seed": seed, "batch_size": batch, "model_revision": self.revision,
                   "trainable_parameters": sum(t.size for t in trained.values()),
                   "prompt_tokens_per_epoch": sum(len(p) for row in labels for p, _ in row),
                   "target_tokens_per_epoch": sum(len(t) for row in labels for _, t in row),
                   "seconds": round(monotonic() - start, 2)}
        self.adapters.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.adapters) as temp:
            directory = Path(temp) / name
            directory.mkdir()
            (directory / "adapter_config.json").write_text(json.dumps(cfg))
            (directory / "training.json").write_text(json.dumps(metrics))
            mx.save_safetensors(str(directory / "adapters.safetensors"), trained)
            directory.rename(destination)
        self.model.eval()
        self.active = name
        return metrics

    def dispatch(self, request):
        if request["op"] == "ping":
            return {"model": self.repo, "revision": self.revision,
                    "device": mx.device_info()["device_name"], "max_value_tokens": MAX_VALUE_TOKENS}
        return super().dispatch(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=tuple(MODELS), required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.download_only:
        print(download_model(args.role))
        return
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        worker = FormWorker(args.adapters, args.role)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request["op"] == "quit":
                    print('{"ok":true}', file=protocol, flush=True)
                    break
                reply = {"ok": True, **worker.dispatch(request)}
            except Exception as err:
                reply = {"ok": False, "error": f"{type(err).__name__}: {err}"}
            print(json.dumps(reply), file=protocol, flush=True)


if __name__ == "__main__":
    main()
