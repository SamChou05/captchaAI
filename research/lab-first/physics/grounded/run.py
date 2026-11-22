"""Run source-worker holdout, learner transfer and preference-pair diagnostics."""

import argparse
import json
from pathlib import Path

import broad
import check_formula
import dpostudent
import keys
import laws
import numpy as np
import onsite
import pairs
import substitute
import transfer
from common import load, metadata


def features(folder, file):
    rows = load("people")
    quality = []
    features = []
    for row in rows:
        with np.load(Path(folder) / (row["id"] + ".npz")) as source:
            quality.append(1 - source["score"])
            if row["gen"] == "veo":
                features.append(source["features"].astype(np.float64))
    z = np.stack(features)
    np.savez_compressed(
        file,
        ids=np.array([r["id"] for r in rows]),
        quality=quality,
        gram=(z @ z.T),
    )


def run(rows, gram):
    veo = rows[::2]
    assert all(r["gen"] == "veo" for r in veo)
    return {
        "metadata": metadata(veo),
        "same_video": onsite.analysis(veo),
        "new_videos": transfer.analysis(veo, gram),
        "preference": pairs.analysis(rows),
        "keys": keys.key(veo),
        "laws": laws.analysis(veo),
        "broad": broad.rates(broad.load()),
        "pair_transfer": dpostudent.study(rows),
        "substitute": substitute.study(rows),
        "formula_controls": check_formula.study(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--higher-resolution", action="store_true")
    args = parser.parse_args()
    source = "frozen4.npz" if args.higher_resolution else "frozen.npz"
    if args.extract:
        features(args.extract, source)
    else:
        data = load(src=source)
        gram = np.load(source)["gram"]
        outputs = run(data, gram)
        if args.higher_resolution:
            # Keep only the outcome comparisons that depend on the changed features.
            outputs = {
                "higher_resolution": {
                    "same_video": {
                        k: {
                            a: d["all"][a]
                            for a in (
                                "mean",
                                "all_vote_minus_all",
                                "all_bit_minus_all",
                                "ensemble_vote_minus_ensemble",
                            )
                        }
                        for k, d in outputs["same_video"].items()
                    },
                    "new_videos": {
                        k: {
                            a: d[a]
                            for a in (
                                "mean",
                                "all_human_minus_all_phyjudge",
                                "all_human_minus_all_codex",
                                "features_human_minus_features_phyjudge",
                            )
                        }
                        for k, d in outputs["new_videos"].items()
                    },
                    "pair_accuracy": outputs["preference"]["all"]["metrics"][
                        "preference_agreement"
                    ],
                }
            }
        for key, v in outputs.items():
            file = Path(key + ".json")
            body = json.dumps(v, indent=2) + "\n"
            if args.verify:
                assert json.loads(file.read_text()) == json.loads(body)
            else:
                file.write_text(body)
        print("verified" if args.verify else "computed", ",".join(outputs))
