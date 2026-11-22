"""Run all numeric VBench experiments on archived scores."""

import argparse
import json
from pathlib import Path

import numpy as np

import audit
import features
import metrics
import mixture
import onitem
import swap
import tie
import transfer


def main():
    groups, y, x, outcome, meta = features.load()
    valid = y != 0
    machine = metrics.means(x, y, transfer.conflict(x))
    ties = {}
    for k, pred in [
        ("always_tie", np.zeros_like(y)),
        ("codex", x["codex"]),
        ("qpair_hard", x["qpair_hard"]),
        ("event", np.sign(x["event_graded"])),
    ]:
        ties[k] = dict(
            accuracy=float((pred == y).mean()),
            tie_rate=float((pred == 0).mean()),
            decisive_agreement=float((pred[valid] == y[valid]).mean()),
        )
    comp = {}
    w = metrics.weights(groups)
    direct = metrics.classify(x["codex"], y)
    ref = metrics.classify(x["qwen_match"], y)
    shuffled = metrics.classify(x["qwen_ends"], y)
    for name, v in [("codex", direct), ("qwen_full_vs_endpoints", ref - shuffled)]:
        comp[name] = {
            "all": metrics.interval(w, v),
            "decisive": metrics.interval(w, v, valid),
        }
    return {
        "audit": audit.audit(),
        "raw": dict(meta=meta, automatic=machine, ternary=ties, ci=comp),
        "transfer": transfer.study(groups, x, y),
        "swap": swap.study(groups, y),
        "tie": tie.study(groups, x, y),
        "mixture": mixture.analyze(groups, x, y),
        "generator_holdout": transfer.generator_holdout(groups, x, y),
        "onitem": onitem.study(groups, y, x, outcome),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = main()
    for name, value in out.items():
        dst = Path(name + ".json")
        body = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.verify:
            assert json.loads(dst.read_text()) == json.loads(body)
        else:
            dst.write_text(body)
    print("verified" if args.verify else "computed", ", ".join(out))
