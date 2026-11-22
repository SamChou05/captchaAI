"""Join published aggregate ratings, contemporary forecasts and click specialists."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, digest, table


def jsonl(path):
    return [json.loads(r) for r in path.read_text().splitlines()]


def model_ratings():
    # Raw files use the same item order as the benchmark. Use the original
    # predictions: the release's Coverage.xlsx repeats Option_Order.xlsx.
    auto = {}
    with ZipFile(ROOT / "hitl.zip") as z:
        for name in z.namelist():
            if "/Result/Task" not in name or not name.lower().endswith(
                "/zero_shot/pred.txt"
            ):
                continue
            fields = name.split("/")
            if fields[4] not in ("Pred(temp=0)", "Pred[temp=0]"):
                continue
            task = fields[2][:5] if len(fields) == 7 else fields[5]
            auto[task, fields[3]] = list(map(int, z.read(name).splitlines()))
    names = ["Task1", "Task2", "Coverage", "Diversity", "Importance Order"]
    models = ["GPT-4", "Claude 3", "Cohere Command R", "Mistral"]
    return np.asarray([[auto[t, m] for m in models] for t in names]).transpose(2, 0, 1)


def crowd():
    out = {}
    for p, c, s, r, a in zip(
        table("panes"),
        table("claims"),
        table("aspect"),
        table("click"),
        model_ratings(),
        strict=True,
    ):
        assert p[:7] == c[:7] == s[:7] == r[:7]
        id = digest(*p[:7])[:20]
        human = list(map(int, [p[7], c[12], s[7], s[8], s[10], s[9]]))
        out[id] = {
            "human": human,
            "rating": [int(v) for v in c[7:12] if v],
            "gpt": a[:, 0],
            "mean": a.mean(axis=1),
        }
    return out


def pack(path):
    model_names = ("qwen", "gemma")
    records = jsonl(ROOT / "questions.jsonl")
    pred = {}
    for model in model_names:
        ps = jsonl(ROOT / (model + ".jsonl"))
        scores = {r["id"]: r["logp"] for r in ps}
        assert len(scores) == len(ps) == len(records)
        ranks = {}
        choices = {}
        for r in records:
            v = np.array(scores[r["id"]])
            v -= v.mean()
            assert len(v) == r["n"]
            if r["task"] == "pane":
                for id, x in zip(r["ids"], v, strict=True):
                    ranks.setdefault(id, []).append(x)
            else:
                [id] = r["ids"]
                choices.update({id + str(i): x for i, x in enumerate(v)})
        assert all(len(t) == 2 for t in ranks.values())
        pred[model] = {
            "pane": {k: np.mean(v) for k, v in ranks.items()},
            "option": choices,
        }
    trained = json.loads((ROOT / "specialist.json").read_text())
    out = {}
    for t in ("pane", "option"):
        ids = sorted(set(trained[t]) & set(pred["qwen"][t]))
        out[t + "_ids"] = np.array(ids)
        out[t] = np.array(
            [trained[t][id] + [pred[m][t][id] for m in model_names] for id in ids],
            dtype="float32",
        )
    hints = {}
    sources = [r for r in records if r["task"] == "pane"][::2]
    qwen = {r["id"]: r["logp"] for r in jsonl(ROOT / "qwen.jsonl")}
    extra = {r["id"]: r["logp"] for r in jsonl(ROOT / "hints/qwen.jsonl")}
    assert len(extra) == 2 * len(sources)
    for r in sources:
        key = r["id"]
        for i, base, h, gpt in zip(
            r["ids"],
            qwen[key],
            extra[digest("human", key)[:20]],
            extra[digest("gpt", key)[:20]],
            strict=True,
        ):
            hints[i] = [base, h, gpt]
    out["hints"] = np.asarray([hints[i] for i in out["pane_ids"]], dtype="float32")
    np.savez_compressed(path, **out)


def features(path):
    with np.load(path) as data:
        results = {
            t: dict(zip(data[t + "_ids"], data[t], strict=True))
            for t in ("pane", "option")
        }
        results["hints"] = dict(zip(data["pane_ids"], data["hints"], strict=True))
        return results


def prepare_hints():
    annotations = crowd()
    panes = [r for r in jsonl(ROOT / "questions.jsonl") if r["task"] == "pane"]
    output = []
    for s in panes[::2]:
        for arm in ["human", "gpt"]:
            parts = []
            for k, id in enumerate(s["ids"]):
                rating = annotations[id][arm][1:5]
                parts.append(f"{chr(k + 65)} " + "/".join(map(str, rating)))
            note = (
                "Offline quality ratings for each menu are provided in order of overall quality, coverage of possible intents, diversity, and quality of answer order. Each score is from 1 (worst) to 5 (best). "
                + ", ".join(parts)
                + "."
            )
            lines = s["text"].splitlines()
            lines.insert(-1, note)
            output.append(
                dict(s, id=digest(arm, s["id"])[:20], task=arm, text="\n".join(lines))
            )
    folder = ROOT / "hints"
    folder.mkdir(exist_ok=True)
    (folder / "questions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in output)
    )


if __name__ == "__main__":
    prepare_hints()
