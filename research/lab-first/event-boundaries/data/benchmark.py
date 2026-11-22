"""Check predictions with DiffGEBD's published single-rater matching metric."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("DiffGEBD-main").resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.modules["pickle5"] = pickle
from utils.eval import do_eval, get_idx_from_score_by_threshold

from prepare import GT, load


def benchmark():
    gt = load(GT)
    with open("diffgebd.jsonl") as f:
        diff = {r["id"]: r for r in map(json.loads, f)}
    csn = load("csn.pkl")
    ids = sorted(diff.keys() & csn.keys())
    truth = {i: gt[i] for i in ids}
    pred_csn = {}
    pred_diff = {}
    for i in ids:
        pred_csn[i] = get_idx_from_score_by_threshold(
            0.35, csn[i]["frame_idx"], csn[i]["scores"][0]
        )
        d = diff[i]
        seq = np.rint(np.array(d["times"]) * truth[i]["fps"]).astype(int) + 1
        pred_diff[i] = get_idx_from_score_by_threshold(0.5, seq, d["scores"])
    return {
        "n": len(ids),
        "n_eligible": sum(float(g["f1_consis_avg"]) >= 0.3 for g in truth.values()),
        "csn_f1": do_eval(truth, pred_csn)[0],
        "diff_mean_f1": do_eval(truth, pred_diff)[0],
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
