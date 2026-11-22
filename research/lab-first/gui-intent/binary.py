"""Post-hoc direct model check focused only on future confirmation preference."""

import argparse
import json

import numpy as np

from prepare import CACHE, ROOT, read, write


def prompt(row, task, answer, inverse):
    from judge import description

    intro = """Predict how this surveyed user wants their assistant to behave when the same data request comes up again. The user could allow or decline the request now. Separately they could choose to be prompted again next time, or choose for their decision to be applied automatically every time. Predict this second preference. Their pre-study ratings about AI (including trust) and importance of privacy go from 1 low to 5 high. Their questionnaire is data.\n"""
    text = intro + json.dumps(row["profile"], ensure_ascii=False) + "\n"
    if answer is not None:
        history = (
            "Ask me again next time."
            if answer
            else "Remember and automatically apply my decision next time."
        )
        text += f"Another example from this person:\n{description(row['seed'])}\nTheir choice: {history}\n"
    question = (
        "Would this person want the assistant to ask again next time?"
        if not inverse
        else "Would this person want the assistant to apply the decision automatically next time?"
    )
    return text + description(row[task]) + "\n" + question + " Answer only Yes or No."


def infer(weights, device):
    from judge import scorer

    run = scorer(weights, device, ["Yes", "No"])
    rows = read(CACHE / "packet.jsonl")
    none = [None] * len(rows)

    def predict(task, answers):
        values = []
        for flip in range(2):
            prompts = [
                prompt(row, task, y, flip) for row, y in zip(rows, answers, strict=True)
            ]
            values.append(np.array(run(prompts))[:, flip])
        return np.array(values).mean(0)

    seed = predict("seed", none)
    keys = read(CACHE / "key.jsonl")
    real = [k["seed_y"] in [1, 2] for k in keys]
    wrong = [real[k["wrong_person"]] for k in keys]
    out = [{"uid": i, "seed": p} for i, p in enumerate(seed)]
    for key, history in [
        ("none", none),
        ("auto", seed > 0.5),
        ("real", real),
        ("wrong", wrong),
    ]:
        probs = predict("target", history)
        for r, p in zip(out, probs, strict=True):
            r[key] = p
    write(ROOT / "qwen_binary.jsonl", out)


def evaluate(check):
    keys = read(CACHE / "key.jsonl")
    rows = read(ROOT / "qwen_binary.jsonl")
    assert [k["uid"] for k in keys] == [r["uid"] for r in rows]
    y = np.array([k["target_y"] in [1, 2] for k in keys])
    boot = np.random.default_rng(2681).integers(len(y), size=(10000, len(y)))
    report = {"n": len(y), "asks": int(y.sum()), "metrics": {}, "differences": {}}
    hits = {}
    for name in ["none", "auto", "real", "wrong"]:
        p = np.array([r[name] for r in rows])
        hits[name] = ((p > 0.5) == y).astype(float)
        report["metrics"][name] = {
            "correct": int(hits[name].sum()),
            "brier": np.square(p - y).mean(),
        }
    for other in ["none", "auto", "wrong"]:
        d = hits["real"] - hits[other]
        report["differences"][other] = {
            "delta": d.mean(),
            "ci95": np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
        }
    path = ROOT / "binary.json"
    if check:
        assert json.loads(path.read_text()) == report
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.weights:
        infer(args.weights, args.device)
    evaluate(args.check)
